"""Native CUDA rigid SAP broadphase integrated into MuJoCo Warp."""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import os
from pathlib import Path
from typing import Optional
import weakref

import numpy as np
import warp as wp

from mujoco_warp._src import collision_core
from mujoco_warp._src import types
from mujoco_warp._src.warp_util import event_scope

_MIN_PRIMITIVE_COUNT = 64
_MAX_PRIMITIVE_COUNT = 4096
_MIN_ACTIVE_GEOM_COUNT = 64
_MIN_STAGING_MULTIPLIER = 4
_CONMAX_STAGING_MULTIPLIER = 2
_BLOCK_SIZE = 128

_LIB_PATH = Path(__file__).parent / "libnative_sap.so"
_LIB: Optional[ctypes.CDLL] = None
if _LIB_PATH.exists():
  _LIB = ctypes.CDLL(str(_LIB_PATH))
  _LIB.sap_compute_bounds.argtypes = [
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint64,
  ]
  _LIB.sap_sort.argtypes = [
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint64,
  ]
  _LIB.sap_sweep.argtypes = [
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_uint64,
  ]


@wp.struct
class _CollisionData:
  ngeom: int
  naconmax: int
  geom_aabb: wp.array3d[wp.vec3]
  geom_rbound: wp.array2d[float]
  geom_margin: wp.array2d[float]
  geom_gap: wp.array2d[float]
  pair_margin: wp.array2d[float]
  pair_gap: wp.array2d[float]
  geom_type: wp.array[int]
  geom_dataid: wp.array2d[int]
  geom_bodyid: wp.array[int]
  pair_ids: wp.array[wp.vec2i]
  geom_xpos: wp.array2d[wp.vec3]
  geom_xquat: wp.array2d[wp.quat]
  geom_dx: wp.array2d[wp.vec3]
  geom_sweep: wp.array2d[float]
  body_awake: wp.array2d[int]
  body_awake_prev: wp.array2d[int]
  woke: wp.array[int]
  ncollision: wp.array[int]
  overflow: wp.array[int]
  collision_pair: wp.array[wp.vec2i]
  collision_pairid: wp.array[wp.vec2i]
  collision_worldid: wp.array[int]


@dataclasses.dataclass
class Workspace:
  """Pre-allocated graph-capture-safe buffers for native CUDA SAP."""

  world_aabb_lower: wp.array
  world_aabb_upper: wp.array
  axes: wp.array
  sorted_ids: wp.array
  staged_count: wp.array
  staged_pairs: wp.array
  active_geoms: wp.array
  special_pairs: wp.array
  active_geom_count: int
  all_special_pairs_default: bool
  dummy_dx: wp.array
  dummy_sweep: wp.array


@dataclasses.dataclass
class _ModelMetadata:
  active_geoms: wp.array
  special_pairs: wp.array
  active_geom_count: int
  all_special_pairs_default: bool


_MODEL_METADATA: dict[int, _ModelMetadata] = {}


def register_model_metadata(
  m: types.Model,
  ngeom: int,
  geom_type_np: np.ndarray,
  pairs_np: np.ndarray,
  pair_ids_np: np.ndarray,
) -> None:
  """Precompute static SAP eligibility arrays on CPU during put_model."""
  if not (_MIN_PRIMITIVE_COUNT <= ngeom <= _MAX_PRIMITIVE_COUNT):
    return
  pairs = np.asarray(pairs_np, dtype=np.int32)
  pair_ids = np.asarray(pair_ids_np, dtype=np.int32)
  geom_types = np.asarray(geom_type_np, dtype=np.int32)
  if pairs.size == 0:
    return
  plane_type = int(types.GeomType.PLANE)
  special = np.any(pair_ids >= 0, axis=1) | np.any(geom_types[pairs] == plane_type, axis=1)
  all_special_default = bool(np.all(pair_ids[special] == -1))
  ordinary = pairs[~special]
  active_geoms_np = np.zeros(ngeom, dtype=np.int32)
  active_geoms_np[ordinary.reshape(-1)] = 1
  active_count = int(np.count_nonzero(active_geoms_np))
  special_pairs_np = np.ascontiguousarray(pairs[special].reshape(-1, 2), dtype=np.int32)
  device = m.geom_type.device
  key = id(m)
  with wp.ScopedDevice(device):
    _MODEL_METADATA[key] = _ModelMetadata(
      active_geoms=wp.array(active_geoms_np, dtype=int),
      special_pairs=wp.array(special_pairs_np, dtype=int),
      active_geom_count=active_count,
      all_special_pairs_default=all_special_default,
    )
  weakref.finalize(m, _MODEL_METADATA.pop, key, None)


def should_default(m: types.Model) -> bool:
  """Return whether `m` qualifies for automatic `SAP_NATIVE` selection."""
  if not is_enabled():
    return False
  meta = _MODEL_METADATA.get(id(m))
  return meta is not None and meta.active_geom_count >= _MIN_ACTIVE_GEOM_COUNT


def is_enabled() -> bool:
  return _LIB is not None and os.environ.get("MJWARP_DISABLE_NATIVE_SAP", "0") != "1"


def prepare_workspace(m: types.Model, d: types.Data, *, force: bool = False) -> Optional[Workspace]:
  """Allocate graph-capture-safe workspace if native SAP applies."""
  if not is_enabled():
    return None
  device = d.geom_xpos.device
  if device is None or not device.is_cuda:
    return None
  if 3 * d.nworld * m.ngeom >= (1 << 31):
    return None
  meta = _MODEL_METADATA.get(id(m))
  if meta is None:
    return None
  if not force and meta.active_geom_count < _MIN_ACTIVE_GEOM_COUNT:
    return None

  max_pairs = m.ngeom * (m.ngeom - 1) // 2
  per_world_con = d.naconmax // max(1, d.nworld)
  capacity = min(
    max_pairs,
    max(_MIN_STAGING_MULTIPLIER * m.ngeom, _CONMAX_STAGING_MULTIPLIER * per_world_con),
  )

  with wp.ScopedDevice(device):
    return Workspace(
      world_aabb_lower=wp.empty((3, d.nworld, m.ngeom), dtype=float),
      world_aabb_upper=wp.empty((3, d.nworld, m.ngeom), dtype=float),
      axes=wp.empty(d.nworld, dtype=int),
      sorted_ids=wp.empty((d.nworld, m.ngeom), dtype=int),
      staged_count=wp.empty(d.nworld, dtype=int),
      staged_pairs=wp.empty((d.nworld, capacity), dtype=wp.vec2i),
      active_geoms=meta.active_geoms,
      special_pairs=meta.special_pairs,
      active_geom_count=meta.active_geom_count,
      all_special_pairs_default=meta.all_special_pairs_default,
      dummy_dx=wp.zeros((1, 1), dtype=wp.vec3),
      dummy_sweep=wp.zeros((1, 1), dtype=float),
    )


@wp.func
def _pair_index(ngeom: int, geom1: int, geom2: int) -> int:
  return geom1 * (2 * ngeom - geom1 - 3) // 2 + geom2 - 1


@wp.func
def _sleep_filtered(first: int, second: int) -> bool:
  return (
    first == int(types.SleepState.ASLEEP)
    and (second == int(types.SleepState.ASLEEP) or second == int(types.SleepState.STATIC))
  ) or (second == int(types.SleepState.ASLEEP) and first == int(types.SleepState.STATIC))


@functools.cache
def _filter_kernel(
  filter_flags: int,
  dimensions: tuple[int, int, int, int, int, int],
  enable_sleep: bool,
  incremental: bool,
  check_woke: bool,
  dataid_batch_count: int,
  default_special_pair_ids: bool,
) -> wp.Kernel:
  from mujoco_warp._src import collision_driver

  spatial_filter = collision_driver._broadphase_filter(filter_flags, *dimensions, False)

  @wp.func
  def emit_pair(
    state: _CollisionData,
    world: int,
    geom1: int,
    geom2: int,
    pair_ids: wp.vec2i,
    from_sweep: bool,
  ) -> None:
    type1 = state.geom_type[geom1]
    type2 = state.geom_type[geom2]
    if wp.static(dataid_batch_count > 1):
      if not from_sweep:
        batch = world % dataid_batch_count
        if collision_driver._mesh_missing(state.geom_dataid, geom1, type1, batch) or collision_driver._mesh_missing(
          state.geom_dataid, geom2, type2, batch
        ):
          return
    if wp.static(enable_sleep):
      body1 = state.geom_bodyid[geom1]
      body2 = state.geom_bodyid[geom2]
      awake1 = state.body_awake[world, body1]
      awake2 = state.body_awake[world, body2]
      if _sleep_filtered(awake1, awake2):
        return
      if wp.static(incremental):
        previous1 = state.body_awake_prev[world, body1]
        previous2 = state.body_awake_prev[world, body2]
        if not _sleep_filtered(previous1, previous2):
          return
    if (not from_sweep and pair_ids[1] >= 0) or spatial_filter(
      state.geom_aabb,
      state.geom_rbound,
      state.geom_margin,
      state.geom_gap,
      state.pair_margin,
      state.pair_gap,
      state.geom_xpos,
      state.geom_xquat,
      state.geom_dx,
      state.geom_sweep,
      geom1,
      geom2,
      type1,
      type2,
      pair_ids[0],
      world,
    ):
      collision_driver._add_geom_pair(
        state.naconmax,
        geom1,
        geom2,
        type1,
        type2,
        world,
        pair_ids,
        state.ncollision,
        state.collision_pair,
        state.collision_pairid,
        state.collision_worldid,
      )

  @wp.kernel(module="unique")
  def filter_candidates(
    state: _CollisionData,
    count: wp.array[int],
    pairs: wp.array2d[wp.vec2i],
    special: wp.array2d[int],
  ) -> None:
    if wp.static(check_woke):
      if state.woke[0] == 0:
        return
    thread = int(wp.tid())
    world = thread // state.ngeom
    index = thread % state.ngeom
    end = count[world]
    if end > pairs.shape[1]:
      if index == 0:
        wp.atomic_or(state.overflow, world, wp.static(types.OverflowType.BROADPHASE))
      end = pairs.shape[1]
    while index < end:
      pair = pairs[world, index]
      pair_ids = state.pair_ids[_pair_index(state.ngeom, pair[0], pair[1])]
      if pair_ids[0] == -1 and pair_ids[1] < 0:
        emit_pair(state, world, pair[0], pair[1], pair_ids, True)
      index += state.ngeom
    special_index = thread % state.ngeom
    while special_index < special.shape[0]:
      geom1 = special[special_index, 0]
      geom2 = special[special_index, 1]
      pair_ids = (
        wp.vec2i(wp.int32(-1))
        if wp.static(default_special_pair_ids)
        else state.pair_ids[_pair_index(state.ngeom, geom1, geom2)]
      )
      emit_pair(state, world, geom1, geom2, pair_ids, False)
      special_index += state.ngeom

  return filter_candidates


@event_scope
def sap_broadphase(
  m: types.Model,
  d: types.Data,
  ctx: collision_core.CollisionContext,
  workspace: Workspace,
  awake_prev: Optional[wp.array] = None,
  woke: Optional[wp.array] = None,
) -> None:
  """Run native CUDA rigid SAP broadphase."""
  assert _LIB is not None
  incremental = awake_prev is not None
  if not incremental:
    with wp.ScopedDevice(workspace.sorted_ids.device):
      stream = wp.get_stream().cuda_stream or 0
      _LIB.sap_compute_bounds(
        m.ngeom,
        d.nworld,
        m.geom_aabb.ptr,
        m.geom_aabb.shape[0],
        m.geom_rbound.ptr,
        m.geom_rbound.shape[0],
        m.geom_margin.ptr,
        m.geom_margin.shape[0],
        m.geom_gap.ptr,
        m.geom_gap.shape[0],
        m.geom_type.ptr,
        m.geom_dataid.ptr,
        m.geom_dataid.shape[0],
        workspace.active_geoms.ptr,
        d.geom_xquat.ptr,
        d.geom_xpos.ptr,
        workspace.world_aabb_lower.ptr,
        workspace.world_aabb_upper.ptr,
        workspace.axes.ptr,
        stream,
      )
      _LIB.sap_sort(
        m.ngeom,
        d.nworld,
        workspace.world_aabb_lower.ptr,
        workspace.world_aabb_upper.ptr,
        workspace.axes.ptr,
        workspace.sorted_ids.ptr,
        stream,
      )
      _LIB.sap_sweep(
        m.ngeom,
        d.nworld,
        workspace.world_aabb_lower.ptr,
        workspace.world_aabb_upper.ptr,
        workspace.axes.ptr,
        workspace.sorted_ids.ptr,
        m.geom_bodyid.ptr,
        workspace.staged_count.ptr,
        workspace.staged_pairs.ptr,
        workspace.staged_pairs.shape[1],
        stream,
      )

  check_woke = incremental and (woke is not None)
  state = _CollisionData()
  state.ngeom = m.ngeom
  state.naconmax = d.naconmax
  state.geom_aabb = m.geom_aabb
  state.geom_rbound = m.geom_rbound
  state.geom_margin = m.geom_margin
  state.geom_gap = m.geom_gap
  state.pair_margin = m.pair_margin
  state.pair_gap = m.pair_gap
  state.geom_type = m.geom_type
  state.geom_dataid = m.geom_dataid
  state.geom_bodyid = m.geom_bodyid
  state.pair_ids = m.nxn_pairid
  state.geom_xpos = d.geom_xpos
  state.geom_xquat = d.geom_xquat
  state.geom_dx = workspace.dummy_dx
  state.geom_sweep = workspace.dummy_sweep
  state.body_awake = d.body_awake
  state.body_awake_prev = d.body_awake if awake_prev is None else awake_prev
  state.woke = d.nacon if woke is None else woke
  state.ncollision = d.ncollision
  state.overflow = d.overflow
  state.collision_pair = ctx.collision_pair
  state.collision_pairid = ctx.collision_pairid
  state.collision_worldid = ctx.collision_worldid

  dimensions = (
    m.geom_aabb.shape[0],
    m.geom_rbound.shape[0],
    m.geom_margin.shape[0],
    m.geom_gap.shape[0],
    m.pair_margin.shape[0],
    m.pair_gap.shape[0],
  )
  kernel = _filter_kernel(
    int(m.opt.broadphase_filter | types.BroadphaseFilter.AABB),
    dimensions,
    bool(m.opt.enableflags & types.EnableBit.SLEEP),
    incremental,
    check_woke,
    m.geom_dataid.shape[0],
    workspace.all_special_pairs_default,
  )
  wp.launch(
    kernel,
    dim=d.nworld * m.ngeom,
    inputs=[state, workspace.staged_count, workspace.staged_pairs, workspace.special_pairs],
    device=workspace.active_geoms.device,
    block_dim=_BLOCK_SIZE,
  )
