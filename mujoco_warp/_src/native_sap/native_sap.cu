#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cub/block/block_load.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_store.cuh>
#include <cub/warp/warp_load.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cub/warp/warp_store.cuh>
#include <cuda/bit>
#include <cuda/std/functional>
#include <cuda/std/limits>

#include "native_sap.h"

namespace sap {

namespace {

struct Bound {
  Float3 lower;
  Float3 upper;
};
static_assert(alignof(Bound) == 4);

__device__ Bound EmptyBound() {
  constexpr float kInf = cuda::std::numeric_limits<float>::infinity();
  return Bound{
      .lower = {kInf, kInf, kInf},
      .upper = {-kInf, -kInf, -kInf},
  };
}

struct ComponentwiseMinimum {
  __device__ Float3 operator()(Float3 left, Float3 right) const {
    return Float3{
        fminf(left[0], right[0]),
        fminf(left[1], right[1]),
        fminf(left[2], right[2]),
    };
  }
};
struct ComponentwiseMaximum {
  __device__ Float3 operator()(Float3 left, Float3 right) const {
    return Float3{
        fmaxf(left[0], right[0]),
        fmaxf(left[1], right[1]),
        fmaxf(left[2], right[2]),
    };
  }
};

/// Transform geometry local AABB to world AABB. If geometry is excluded from
/// collision, return false and set center to origin and bound to empty.
__device__ bool TransformGeometryBound(int world_id, int geometry_id,
                                       BoundInput bound_input, Float3& center,
                                       Bound& bound) {
  bound = EmptyBound();
  center = {0.0F, 0.0F, 0.0F};

  int dataid_batch = world_id % bound_input.geom_dataid.extent(0);
  constexpr int kMeshType = 7;  // MuJoCo mjGEOM_MESH enum value.
  // By mujoco's convention, geometry is absent from simulation if
  // batching is enabled and type == mesh and dataid == -1.
  bool missing = bound_input.geom_dataid.extent(0) > 1 &&
                 bound_input.geom_type[geometry_id] == kMeshType &&
                 bound_input.geom_dataid(dataid_batch, geometry_id) < 0;
  if (bound_input.active_geoms[geometry_id] == 0 || missing) {
    return false;
  }

  int aabb_batch = world_id % bound_input.geom_aabb.extent(0);
  int margin_batch = world_id % bound_input.geom_margin.extent(0);
  float margin = bound_input.geom_margin(margin_batch, geometry_id);
  int gap_batch = world_id % bound_input.geom_gap.extent(0);
  float gap = bound_input.geom_gap(gap_batch, geometry_id);

  int radius_batch = world_id % bound_input.geom_rbound.extent(0);
  float radius = bound_input.geom_rbound(radius_batch, geometry_id);
  float padding = fmaxf(0.0F, margin + gap);

  float q0 = bound_input.geom_xquat(world_id, geometry_id, 0);
  float q1 = bound_input.geom_xquat(world_id, geometry_id, 1);
  float q2 = bound_input.geom_xquat(world_id, geometry_id, 2);
  float q3 = bound_input.geom_xquat(world_id, geometry_id, 3);
  float q00 = q0 * q0;
  float q01 = q0 * q1;
  float q02 = q0 * q2;
  float q03 = q0 * q3;
  float q11 = q1 * q1;
  float q12 = q1 * q2;
  float q13 = q1 * q3;
  float q22 = q2 * q2;
  float q23 = q2 * q3;
  float q33 = q3 * q3;
  float world_r_geom[3][3] = {
      {q00 + q11 - q22 - q33, 2.0F * (q12 - q03), 2.0F * (q13 + q02)},
      {2.0F * (q12 + q03), q00 - q11 + q22 - q33, 2.0F * (q23 - q01)},
      {2.0F * (q13 - q02), 2.0F * (q23 + q01), q00 - q11 - q22 + q33},
  };

  // Transform AABB from geom frame to world frame:
  //   world_r_geom : rotation matrix from geom_xquat
  //   geom_xpos    : geom_origin_obs_world
  //   geom_aabb[0] : aabb_center_obs_geom
  //   geom_aabb[1] : aabb_half_extents_obs_geom
  //   center       : aabb_center_obs_world
  for (int world_axis = 0; world_axis < 3; ++world_axis) {
    float center_offset = 0.0F;
    float half_extent = 0.0F;
    for (int local_axis = 0; local_axis < 3; ++local_axis) {
      float rot = world_r_geom[world_axis][local_axis];
      center_offset +=
          rot * bound_input.geom_aabb(aabb_batch, geometry_id, 0, local_axis);
      half_extent +=
          fabsf(rot) *
          bound_input.geom_aabb(aabb_batch, geometry_id, 1, local_axis);
    }
    float geom_origin =
        bound_input.geom_xpos(world_id, geometry_id, world_axis);
    center[world_axis] = geom_origin + center_offset;
    half_extent += padding;
    bound.lower[world_axis] = center[world_axis] - half_extent;
    bound.upper[world_axis] = center[world_axis] + half_extent;
    // Both volumes enclose the geometry; their intersection is tighter.
    if (radius > 0.0F) {
      float sphere_radius = radius + padding;
      bound.lower[world_axis] =
          fmaxf(bound.lower[world_axis], geom_origin - sphere_radius);
      bound.upper[world_axis] =
          fminf(bound.upper[world_axis], geom_origin + sphere_radius);
    }
  }
  return true;
}

/// Compute geometry world AABB and select sweep axis.
__global__ void ComputeBoundsKernel(int geometry_count, BoundInput bound_input,
                                    Bounds bounds, span<int> axes) {
  using Reduce = cub::BlockReduce<Float3, kBlockThreadCount>;
  __shared__ Reduce::TempStorage scratch;
  int world_id = blockIdx.x;

  Bound center_bound = EmptyBound();

  for (int geometry_id = threadIdx.x; geometry_id < geometry_count;
       geometry_id += blockDim.x) {
    Float3 center;
    Bound geom_bound;
    if (TransformGeometryBound(world_id, geometry_id, bound_input, center,
                               geom_bound)) {
      center_bound.lower = ComponentwiseMinimum{}(center_bound.lower, center);
      center_bound.upper = ComponentwiseMaximum{}(center_bound.upper, center);
    }
    for (int axis_id = 0; axis_id < 3; ++axis_id) {
      bounds.lower(axis_id, world_id, geometry_id) = geom_bound.lower[axis_id];
      bounds.upper(axis_id, world_id, geometry_id) = geom_bound.upper[axis_id];
    }
  }
  Bound world_bound;
  world_bound.lower =
      Reduce(scratch).Reduce(center_bound.lower, ComponentwiseMinimum{});
  __syncthreads();
  world_bound.upper =
      Reduce(scratch).Reduce(center_bound.upper, ComponentwiseMaximum{});
  if (threadIdx.x == 0) {
    int axis = 0;
    for (int candidate_axis = 1; candidate_axis < 3; ++candidate_axis) {
      if (world_bound.upper[candidate_axis] - world_bound.lower[candidate_axis] >
          world_bound.upper[axis] - world_bound.lower[axis]) {
        axis = candidate_axis;
      }
    }
    axes[world_id] = axis;
  }
}

/// Warp merge sort 32 * ThreadItemCount geometries in a single-warp block.
template <int ThreadItemCount>
__global__ void WarpMergeSortKernel(
    int geometry_count, ConstBounds bounds, span<const int> axes,
    mdspan<int, extents<int, dyn, dyn>> sorted_ids) {
  using KeyLoad =
      cub::WarpLoad<float, ThreadItemCount, cub::WARP_LOAD_TRANSPOSE>;
  using MergeSort = cub::WarpMergeSort<float, ThreadItemCount, 32, int>;
  using ValueStore =
      cub::WarpStore<int, ThreadItemCount, cub::WARP_STORE_TRANSPOSE>;
  union SharedMemLayout {
    KeyLoad::TempStorage keys;
    MergeSort::TempStorage sort;
    ValueStore::TempStorage store;
  };
  __shared__ SharedMemLayout scratch;

  float lower_bounds[ThreadItemCount];
  int values[ThreadItemCount];
  int world_id = blockIdx.x;
  int base_id = world_id * geometry_count;
  const float* key_ptr = &bounds.lower(axes[world_id], world_id, 0);
  KeyLoad(scratch.keys)
      .Load(key_ptr, lower_bounds, geometry_count,
            cuda::std::numeric_limits<float>::infinity());
#pragma unroll
  for (int item_id = 0; item_id < ThreadItemCount; ++item_id) {
    int geometry_id = threadIdx.x * ThreadItemCount + item_id;
    values[item_id] = geometry_id < geometry_count ? base_id + geometry_id : -1;
  }
  __syncwarp();

  MergeSort(scratch.sort)
      .Sort(lower_bounds, values, cuda::std::less<>{}, geometry_count,
            cuda::std::numeric_limits<float>::infinity());
  __syncwarp();

  ValueStore(scratch.store)
      .Store(&sorted_ids(world_id, 0), values, geometry_count);
}

/// Block radix sort BlockSize * ThreadItemCount geometries.
template <int BlockSize, int ThreadItemCount>
__global__ void RadixSortKernel(
    int geometry_count, ConstBounds bounds, span<const int> axes,
    mdspan<int, extents<int, dyn, dyn>> sorted_ids) {
  using KeyLoad = cub::BlockLoad<float, BlockSize, ThreadItemCount,
                                 cub::BLOCK_LOAD_TRANSPOSE>;
  using RadixSort = cub::BlockRadixSort<float, BlockSize, ThreadItemCount, int>;
  using ValueStore = cub::BlockStore<int, BlockSize, ThreadItemCount,
                                     cub::BLOCK_STORE_STRIPED>;
  union SharedMemLayout {
    KeyLoad::TempStorage keys;
    RadixSort::TempStorage sort;
  };
  __shared__ SharedMemLayout scratch;

  float lower_bounds[ThreadItemCount];
  int values[ThreadItemCount];
  int world_id = blockIdx.x;
  int base_id = world_id * geometry_count;
  const float* key_ptr = &bounds.lower(axes[world_id], world_id, 0);
  KeyLoad(scratch.keys)
      .Load(key_ptr, lower_bounds, geometry_count,
            cuda::std::numeric_limits<float>::infinity());
#pragma unroll
  for (int item_id = 0; item_id < ThreadItemCount; ++item_id) {
    int geometry_id = threadIdx.x * ThreadItemCount + item_id;
    values[item_id] = geometry_id < geometry_count ? base_id + geometry_id : -1;
  }
  __syncthreads();

  RadixSort(scratch.sort).SortBlockedToStriped(lower_bounds, values);

  ValueStore().Store(&sorted_ids(world_id, 0), values, geometry_count);
}

void DispatchSort(int geometry_count, int world_count, ConstBounds bounds,
                  span<const int> axes,
                  mdspan<int, extents<int, dyn, dyn>> sorted_ids,
                  cudaStream_t stream) {
  // Based on microbenchmarking on RTX 5080:
  // - for geometry count [64, 512], WarpMergeSort in a 32-thread block is
  //   faster than BlockRadixSort.
  // - for geometry count (512, 4096], BlockRadixSort with 64 threads scales
  //   better.
  // geometry count outside of [64, 4096] range is not supported.
  if (geometry_count <= 64) {
    WarpMergeSortKernel<2><<<world_count, 32, 0, stream>>>(
        geometry_count, bounds, axes, sorted_ids);
    return;
  }
  if (geometry_count <= 128) {
    WarpMergeSortKernel<4><<<world_count, 32, 0, stream>>>(
        geometry_count, bounds, axes, sorted_ids);
    return;
  }
  if (geometry_count <= 256) {
    WarpMergeSortKernel<8><<<world_count, 32, 0, stream>>>(
        geometry_count, bounds, axes, sorted_ids);
    return;
  }
  if (geometry_count <= 512) {
    WarpMergeSortKernel<16><<<world_count, 32, 0, stream>>>(
        geometry_count, bounds, axes, sorted_ids);
    return;
  }
  if (geometry_count <= 1024) {
    RadixSortKernel<64, 16><<<world_count, 64, 0, stream>>>(
        geometry_count, bounds, axes, sorted_ids);
    return;
  }
  if (geometry_count <= 2048) {
    RadixSortKernel<64, 32><<<world_count, 64, 0, stream>>>(
        geometry_count, bounds, axes, sorted_ids);
    return;
  }
  RadixSortKernel<64, 64><<<world_count, 64, 0, stream>>>(
      geometry_count, bounds, axes, sorted_ids);
}

/// Load and reorder SOA AABB into AOS layout so sweep axis is always axis 0.
__device__ Bound LoadBound(ConstBounds bounds, int world_id, int geometry_id,
                           int axis_id) {
  Float3 lower{
      bounds.lower(0, world_id, geometry_id),
      bounds.lower(1, world_id, geometry_id),
      bounds.lower(2, world_id, geometry_id),
  };
  Float3 upper{
      bounds.upper(0, world_id, geometry_id),
      bounds.upper(1, world_id, geometry_id),
      bounds.upper(2, world_id, geometry_id),
  };
  return Bound{
      .lower =
          {
              lower[axis_id],
              lower[(axis_id + 1) % 3],
              lower[(axis_id + 2) % 3],
          },
      .upper =
          {
              upper[axis_id],
              upper[(axis_id + 1) % 3],
              upper[(axis_id + 2) % 3],
          },
  };
}

__device__ bool Intersects(const Bound& a, const Bound& b) {
  return a.lower[0] <= b.upper[0] && b.lower[0] <= a.upper[0] &&
         a.lower[1] <= b.upper[1] && b.lower[1] <= a.upper[1] &&
         a.lower[2] <= b.upper[2] && b.lower[2] <= a.upper[2];
}

__global__ void SweepKernel(
    int geometry_count, int tile_size, ConstBounds bounds, span<const int> axes,
    mdspan<const int, extents<int, dyn, dyn>> sorted_ids,
    span<const int> geom_bodyid, Candidates candidates) {
  // [ sorted Bound ] [ packed (body_id << 12) | local_geom_id ].
  // Both Bound and int align to 4 bytes, so it is safe to cast.
  extern __shared__ std::uint32_t shared_mem[];
  auto* shared_bounds = reinterpret_cast<Bound*>(shared_mem);
  auto* shared_packed = reinterpret_cast<int*>(
      shared_mem + (tile_size * (sizeof(Bound) / sizeof(std::uint32_t))));

  __shared__ int pair_count;
  int world_id = blockIdx.x;
  int base_id = world_id * geometry_count;
  int axis_id = axes[world_id];

  if (threadIdx.x == 0) {
    pair_count = 0;
  }

  for (int tile_begin = 0; tile_begin < geometry_count;
       tile_begin += tile_size) {
    int tile_count = min(tile_size, geometry_count - tile_begin);

    // Load bounds and bit-packed (body_id, local_geom_id) within tile in sorted
    // order.
    for (int i = threadIdx.x; i < tile_count; i += blockDim.x) {
      int local_id = sorted_ids(world_id, tile_begin + i) - base_id;
      shared_bounds[i] = LoadBound(bounds, world_id, local_id, axis_id);
      shared_packed[i] = (geom_bodyid[local_id] << 12) | local_id;
    }
    __syncthreads();

    // Test collision between geometry (ga, gb) where ga ∈ [0, tile end] and gb
    // ∈ [tile start, tile end]. For each ga, 8 threads collaboratively sweep
    // through the tile, testing 8 gb at once. Define above 8 threads block as
    // one query group.
    constexpr int kQueryThreadCount = 8;
    int query_count = tile_begin + tile_count - 1;
    int warp_lane = threadIdx.x % 32;
    int query_thread_id = threadIdx.x % kQueryThreadCount;
    int query_group_id = threadIdx.x / kQueryThreadCount;
    int query_group_count = blockDim.x / kQueryThreadCount;
    auto query_group_mask = cuda::bitmask<std::uint32_t>(
        warp_lane - query_thread_id, kQueryThreadCount);
    for (int ga = query_group_id; ga < query_count; ga += query_group_count) {
      int ga_local;
      int ga_body;
      Bound ga_bound;
      if (ga >= tile_begin) {
        int ga_packed = shared_packed[ga - tile_begin];
        ga_local = ga_packed & 0xFFF;
        ga_body = ga_packed >> 12;
        ga_bound = shared_bounds[ga - tile_begin];
      } else {
        ga_local = sorted_ids(world_id, ga) - base_id;
        ga_body = geom_bodyid[ga_local];
        ga_bound = LoadBound(bounds, world_id, ga_local, axis_id);
      }
      // Implies inactive geometry, pass.
      if (ga_bound.lower[0] > ga_bound.upper[0]) {
        continue;
      }

      for (int query_group_begin = max(0, ga + 1 - tile_begin);
           query_group_begin < tile_count;
           query_group_begin += kQueryThreadCount) {
        int gb = query_group_begin + query_thread_id;
        Bound gb_bound;
        bool has_intersect = false;
        if (gb < tile_count) {
          gb_bound = shared_bounds[gb];
          has_intersect = gb_bound.lower[0] <= ga_bound.upper[0];
        }
        if (__any_sync(query_group_mask, static_cast<int>(has_intersect)) ==
            0) {
          break;
        }

        if (has_intersect && Intersects(ga_bound, gb_bound)) {
          int gb_packed = shared_packed[gb];
          if ((gb_packed >> 12) != ga_body) {
            int gb_local = gb_packed & 0xFFF;
            int output_id = atomicAdd(&pair_count, 1);
            if (output_id < candidates.pairs.extent(1)) {
              candidates.pairs(world_id, output_id, 0) =
                  min(ga_local, gb_local);
              candidates.pairs(world_id, output_id, 1) =
                  max(ga_local, gb_local);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    candidates.pair_count[world_id] = pair_count;
  }
}

}  // namespace

void ComputeBounds(int geometry_count, int world_count, BoundInput geometry,
                   Bounds bounds, span<int> axes, cudaStream_t stream) {
  assert(geometry_count >= kMinPrimitiveCount &&
         geometry_count <= kMaxPrimitiveCount);
  if (world_count == 0) {
    return;
  }
  ComputeBoundsKernel<<<world_count, kBlockThreadCount, 0, stream>>>(
      geometry_count, geometry, bounds, axes);
}

void Sort(int geometry_count, int world_count, ConstBounds bounds,
          span<const int> axes, mdspan<int, extents<int, dyn, dyn>> sorted_ids,
          cudaStream_t stream) {
  assert(geometry_count >= kMinPrimitiveCount &&
         geometry_count <= kMaxPrimitiveCount);
  if (world_count == 0) {
    return;
  }
  DispatchSort(geometry_count, world_count, bounds, axes, sorted_ids, stream);
}

void Sweep(int geometry_count, int world_count, ConstBounds bounds,
           span<const int> axes,
           mdspan<const int, extents<int, dyn, dyn>> sorted_ids,
           span<const int> geom_bodyid, Candidates candidates,
           cudaStream_t stream) {
  assert(geometry_count >= kMinPrimitiveCount &&
         geometry_count <= kMaxPrimitiveCount);
  constexpr int kWarpThreadCount = 32;
  constexpr int kMaxSweepBlockThreadCount = 1024;
  // Based on benchmarks on 5080, 64Kib shared mem budget performs the best.
  constexpr int kMaxTileSharedBytes = 64 * 1024;
  constexpr int kDefaultSharedBytes = 48 * 1024;

  if (world_count == 0) {
    return;
  }
  int max_tile_size =
      static_cast<int>(kMaxTileSharedBytes / (sizeof(Bound) + sizeof(int)));
  int tile_size = std::min(geometry_count, max_tile_size);
  int block_size =
      ((geometry_count + kWarpThreadCount - 1) / kWarpThreadCount) *
      kWarpThreadCount;
  block_size =
      std::clamp(block_size, kWarpThreadCount, kMaxSweepBlockThreadCount);
  int dynamic_shared_mem_size =
      tile_size * static_cast<int>((sizeof(Bound) + sizeof(int)));
  if (dynamic_shared_mem_size > kDefaultSharedBytes) {
    cudaFuncSetAttribute(SweepKernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         dynamic_shared_mem_size);
  }
  SweepKernel<<<world_count, block_size, dynamic_shared_mem_size, stream>>>(
      geometry_count, tile_size, bounds, axes, sorted_ids, geom_bodyid,
      candidates);
}

}  // namespace sap
