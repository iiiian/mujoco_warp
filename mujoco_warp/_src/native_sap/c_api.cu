#include <cuda_runtime_api.h>

#include <cstdint>

#include "native_sap.h"

extern "C" {

void sap_compute_bounds(
    int geometry_count, int world_count, const float* geom_aabb,
    int aabb_batch, const float* geom_rbound, int rbound_batch,
    const float* geom_margin, int margin_batch, const float* geom_gap,
    int gap_batch, const int* geom_type, const int* geom_dataid,
    int dataid_batch, const int* active_geoms, const float* geom_xquat,
    const float* geom_xpos, float* lower, float* upper, int* axes,
    std::uintptr_t stream) {
  using sap::BoundInput;
  using sap::Bounds;
  using sap::dyn;
  using sap::extents;
  using sap::mdspan;
  using sap::span;

  BoundInput input{
      .geom_aabb = mdspan<const float, extents<int, dyn, dyn, 2, 3>>(
          geom_aabb, aabb_batch, geometry_count),
      .geom_rbound = mdspan<const float, extents<int, dyn, dyn>>(
          geom_rbound, rbound_batch, geometry_count),
      .geom_margin = mdspan<const float, extents<int, dyn, dyn>>(
          geom_margin, margin_batch, geometry_count),
      .geom_gap = mdspan<const float, extents<int, dyn, dyn>>(
          geom_gap, gap_batch, geometry_count),
      .geom_type = span<const int>(geom_type, geometry_count),
      .geom_dataid = mdspan<const int, extents<int, dyn, dyn>>(
          geom_dataid, dataid_batch, geometry_count),
      .active_geoms = span<const int>(active_geoms, geometry_count),
      .geom_xquat = mdspan<const float, extents<int, dyn, dyn, 4>>(
          geom_xquat, world_count, geometry_count),
      .geom_xpos = mdspan<const float, extents<int, dyn, dyn, 3>>(
          geom_xpos, world_count, geometry_count),
  };
  Bounds bounds{
      .lower = mdspan<float, extents<int, 3, dyn, dyn>>(lower, world_count,
                                                        geometry_count),
      .upper = mdspan<float, extents<int, 3, dyn, dyn>>(upper, world_count,
                                                        geometry_count),
  };
  sap::ComputeBounds(geometry_count, world_count, input, bounds,
                          span<int>(axes, world_count),
                          reinterpret_cast<cudaStream_t>(stream));
}

void sap_sort(int geometry_count, int world_count, const float* lower,
              const float* upper, const int* axes, int* sorted_ids,
              std::uintptr_t stream) {
  using sap::ConstBounds;
  using sap::dyn;
  using sap::extents;
  using sap::mdspan;
  using sap::span;

  ConstBounds bounds{
      .lower = mdspan<const float, extents<int, 3, dyn, dyn>>(
          lower, world_count, geometry_count),
      .upper = mdspan<const float, extents<int, 3, dyn, dyn>>(
          upper, world_count, geometry_count),
  };
  sap::Sort(geometry_count, world_count, bounds,
                 span<const int>(axes, world_count),
                 mdspan<int, extents<int, dyn, dyn>>(sorted_ids, world_count,
                                                     geometry_count),
                 reinterpret_cast<cudaStream_t>(stream));
}

void sap_sweep(int geometry_count, int world_count, const float* lower,
               const float* upper, const int* axes, const int* sorted_ids,
               const int* geom_bodyid, int* pair_count, int* pairs,
               int pair_capacity, std::uintptr_t stream) {
  using sap::Candidates;
  using sap::ConstBounds;
  using sap::dyn;
  using sap::extents;
  using sap::mdspan;
  using sap::span;

  ConstBounds bounds{
      .lower = mdspan<const float, extents<int, 3, dyn, dyn>>(
          lower, world_count, geometry_count),
      .upper = mdspan<const float, extents<int, 3, dyn, dyn>>(
          upper, world_count, geometry_count),
  };
  Candidates candidates{
      .pair_count = span<int>(pair_count, world_count),
      .pairs = mdspan<int, extents<int, dyn, dyn, 2>>(pairs, world_count,
                                                      pair_capacity),
  };
  sap::Sweep(geometry_count, world_count, bounds,
                  span<const int>(axes, world_count),
                  mdspan<const int, extents<int, dyn, dyn>>(
                      sorted_ids, world_count, geometry_count),
                  span<const int>(geom_bodyid, geometry_count), candidates,
                  reinterpret_cast<cudaStream_t>(stream));
}

}  // extern "C"
