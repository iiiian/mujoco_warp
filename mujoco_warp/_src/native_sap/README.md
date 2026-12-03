# Native CUDA Rigid SAP Broadphase (Prototype)

Experimental prototype integrating a native CUDA rigid Sweep-and-Prune (SAP) broadphase into `mujoco_warp` via a thin `extern "C"` + `ctypes` shim.

## Quick Start

1. Build `libnative_sap.so` (requires CUDA Toolkit 12+ with `nvcc`):

```bash
./mujoco_warp/_src/native_sap/build.sh
```

Override architecture or compiler if needed:

```bash
CUDA_ARCH=sm_90 NVCC=/usr/local/cuda/bin/nvcc ./mujoco_warp/_src/native_sap/build.sh
```

2. Run any benchmark or simulation with `opt.broadphase=sap_native`:

```bash
uv run mjwarp-testspeed <scene.xml> --event_trace=true --override=opt.broadphase=sap_native
```

Compare against existing broadphases:

```bash
uv run mjwarp-testspeed <scene.xml> --event_trace=true --override=opt.broadphase=nxn
uv run mjwarp-testspeed <scene.xml> --event_trace=true --override=opt.broadphase=sap_tile
uv run mjwarp-testspeed <scene.xml> --event_trace=true --override=opt.broadphase=sap_segmented
```

If `libnative_sap.so` is not built, `mujoco_warp` falls back to `nxn_broadphase` automatically.

## Dispatch & Constraints

- Supported range: `64 <= ngeom <= 4096` on CUDA devices (`3 * nworld * ngeom < 2**31`).
- Default selection (`put_model`): selects `BroadphaseType.SAP_NATIVE` when `64 <= ngeom <= 4096` and `active_geom_count >= 64`.
- Explicit override (`--override=opt.broadphase=sap_native`): bypasses the `active_geom_count >= 64` heuristic for scenes within `64 <= ngeom <= 4096`.
- Speculative contacts (`speculative_enabled(m)`) currently fall back to `nxn_broadphase`.
