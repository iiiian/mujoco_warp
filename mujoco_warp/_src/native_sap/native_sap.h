#pragma once

#include <cuda_runtime_api.h>

#include <cuda/std/array>
#include <cuda/std/mdspan>
#include <cuda/std/span>

namespace sap {

constexpr auto dyn = cuda::std::dynamic_extent;
using cuda::std::extents;
using cuda::std::mdspan;
using cuda::std::span;

constexpr int kBlockThreadCount = 128;  // Bounds kernel and CUB reduction.
constexpr int kMinPrimitiveCount = 64;  // Native SAP dispatch threshold.
constexpr int kMaxPrimitiveCount =
    4096;  // Sort capacity and 12-bit geometry IDs.

using Float3 = cuda::std::array<float, 3>;

/// Geometry inputs for constructing world-space AABBs.
struct BoundInput {
  /// Local-space AABB center and half-extents.
  /// Index 0 selects the local AABB center; index 1 selects its half-extents.
  /// Layout: [batch][geometry][center/half-extents][xyz]
  mdspan<const float, extents<int, dyn, dyn, 2, 3>> geom_aabb;
  /// Bounding sphere radius around the geometry origin; zero for planes.
  /// Layout: [batch][geometry]
  mdspan<const float, extents<int, dyn, dyn>> geom_rbound;
  /// Collision margin.
  /// Layout: [batch][geometry]
  mdspan<const float, extents<int, dyn, dyn>> geom_margin;
  /// Collision gap.
  /// Layout: [batch][geometry]
  mdspan<const float, extents<int, dyn, dyn>> geom_gap;
  /// MuJoCo geometry type.
  /// Layout: [geometry]
  span<const int> geom_type;
  /// Mesh/asset identifier.
  /// Layout: [batch][geometry]
  mdspan<const int, extents<int, dyn, dyn>> geom_dataid;
  /// Nonzero for geometries eligible for broadphase collision detection.
  /// Layout: [geometry]
  span<const int> active_geoms;
  /// Quaternion (w, x, y, z) from local to world coordinates.
  /// Layout: [world][geometry][4]
  mdspan<const float, extents<int, dyn, dyn, 4>> geom_xquat;
  /// Local-frame origin in world coordinates.
  /// Layout: [world][geometry][xyz]
  mdspan<const float, extents<int, dyn, dyn, 3>> geom_xpos;
};

/// World-space primitive bounds stored in separate coordinate planes.
struct Bounds {
  /// Lower endpoint along each coordinate axis.
  /// Layout: [xyz][world][primitive]
  mdspan<float, extents<int, 3, dyn, dyn>> lower;
  /// Upper endpoint along each coordinate axis.
  /// Layout: [xyz][world][primitive]
  mdspan<float, extents<int, 3, dyn, dyn>> upper;
};

/// Read-only world-space primitive bounds stored in separate coordinate planes.
struct ConstBounds {
  /// Lower endpoint along each coordinate axis.
  /// Layout: [xyz][world][primitive]
  mdspan<const float, extents<int, 3, dyn, dyn>> lower;
  /// Upper endpoint along each coordinate axis.
  /// Layout: [xyz][world][primitive]
  mdspan<const float, extents<int, 3, dyn, dyn>> upper;
};

/// Bounded per-world output of unfiltered candidate pairs.
struct Candidates {
  /// Total pairs found per world, including pairs exceeding the output
  /// capacity. Layout: [world]
  span<int> pair_count;
  /// World-local primitive indices in ascending order within each pair; pair
  /// order is unspecified. Only the first min(pair_count[world], pair_capacity)
  /// entries per world are written.
  /// Layout: [world][pair][first/second]
  mdspan<int, extents<int, dyn, dyn, 2>> pairs;
};

/// @brief Transform bounds and select the widest center axis per world.
/// @param[in] geometry_count Number of geometries per world.
/// @param[in] world_count Number of worlds.
/// @param[in] geometry Model fields, eligibility flags, and world transforms.
/// @param[out] bounds World-space geometry bounds.
/// @param[out] axes Selected X/Y/Z index for each world.
/// @param[in] stream CUDA stream on which to enqueue the kernel.
void ComputeBounds(int geometry_count, int world_count, BoundInput geometry,
                   Bounds bounds, span<int> axes, cudaStream_t stream);

/// @brief Sort AABB lower bounds along selected axes.
/// @param[in] geometry_count Records per segment, from 64 through 4096
/// inclusive.
/// @param[in] world_count Number of segments to sort.
/// @param[in] bounds World-space SoA bounds.
/// @param[in] axes Selected X/Y/Z index for each world.
/// @param[out] sorted_ids Primitive IDs ordered by lower bound within each
/// world. IDs are encoded as world * primitive_count + primitive.
/// @param[in] stream CUDA stream on which to enqueue the kernel.
void Sort(int geometry_count, int world_count, ConstBounds bounds,
          span<const int> axes, mdspan<int, extents<int, dyn, dyn>> sorted_ids,
          cudaStream_t stream);

/// @brief Sweep sorted bounds and compute collision candidates.
/// @param[in] geometry_count Number of geometries per world.
/// @param[in] world_count Number of worlds.
/// @param[in] bounds Original geometry bounds, used for query boxes.
/// @param[in] axes Per-world sweep axes from ComputeBounds().
/// @param[in] sorted_ids World-major records of flattened primitive IDs in
/// sorted lower-bound order.
/// @param[in] geom_bodyid Owning body index for each geometry, used to prune
/// same-body overlaps before staging.
/// @param[in,out] candidates Output buffers and capacity; counts are
/// overwritten and include overflow, which the caller must check before using
/// output.
/// @param[in] stream CUDA stream on which to enqueue the sweep.
void Sweep(int geometry_count, int world_count, ConstBounds bounds,
           span<const int> axes,
           mdspan<const int, extents<int, dyn, dyn>> sorted_ids,
           span<const int> geom_bodyid, Candidates candidates,
           cudaStream_t stream);

}  // namespace sap
