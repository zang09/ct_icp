# svslam modifications of CT-ICP (branch `svslam`)

This branch holds the modified CT-ICP that svslam uses as its LiDAR tracker (`--track_backbone cticp`). It is
based on the official `old_master` (upstream `jedeschaud/ct_icp`). The modifications were recovered after a disk
failure. Some parts are **original** (the files survived) and some are **reconstructed** (rewritten from how the
surviving code uses them).

## What was changed

| File | Status | Change |
|---|---|---|
| `src/ct_icp/ct_icp.cpp` | original | `PlaneHook`: an external plane source in `CT_ICP_CERES` (once per ICP iteration, `(P, index_frame, options, voxel_map) -> (q, n, w)`). `NativePlanes()`: the official plane source evaluated at arbitrary points. `SolveGN`: a direct Gauss-Newton/IRLS solve of the same objective, selected with `GetRtSolver()` (0 Ceres, 1 GN, 2 Ceres + GN check -> `GnCheck`). `IcpProf`: per-phase timers. `sub_sample_index`: the same subsampling without copying every point. |
| `src/ct_icp/odometry.cpp` | original | `CTICP_SEED` env var seeds the frame shuffle (default = the upstream default seed). `GetMapUpdate()==false`: no voxel map is kept unless `robust_registration` needs it. |
| `svslam/cticp_py.cpp` | original | pybind11 module `cticp_py`: `Odometry(config).register/native/local_map`, `set_hook`, `clear_hook`, `set_native`, `set_solver`, `set_map_update`, `gn_check`, `prof`, the C++ S-NDT cell-table hook (`set_cell_frame`, `cells_lock`/`unlock`, `set_cells`, `cell_query`, `use_cell_hook`, `cell_stats`), `merge_region`, `xform_merge`, `map_size`. It `#include`s `src/slam.cpp` for `read_config`. |
| `svslam/run_ctpy.py` | original | Runs the binding on a KITTI-layout window (hook `none` or `native`). |
| `svslam/patch_hook.py` | original (older variant) | The first version of the hook patch. It is applied on top of the upstream sources. It is kept because it holds the original header text. |
| `src/ct_icp/ct_icp.hpp` | partly reconstructed | `PlaneHook`, `GetPlaneHook`, `NativePlanes`: **original text** (copied verbatim from `patch_hook.py`). `GetRtSolver`, `GetMapUpdate`, `struct GnCheck`, `GetGnCheck`, `struct IcpProf`, `GetIcpProf`: **reconstructed** from how `ct_icp.cpp` and `cticp_py.cpp` use them. |
| `src/ct_icp/odometry.hpp` | original text | `Odometry::VoxelMap()`, `Odometry::Options()` (verbatim from `patch_hook.py`). |
| `src/CMakeLists.txt` | reconstructed | Option `WITH_SVSLAM_BINDING`: `pybind11_add_module(cticp_py ../svslam/cticp_py.cpp)`, output `<build>/src/cticp_py*.so`. |
| `external/CMakeLists.txt` | reconstructed | yaml-cpp is built with `-DCMAKE_POSITION_INDEPENDENT_CODE=ON`, because the static library is linked into the shared module. |
| `svslam/build.sh` | reconstructed | Replaces the lost `build_main.sh` / `build_ext`. |
| `svslam/smoke_test.py` | new | Runs on synthetic scans. |

`readme.md` (top level) is the upstream one. The copy that survived matched upstream commit 70cea30, which is older
than upstream's last two readme-only commits, so it was not an svslam change.

## Build

```bash
bash svslam/build.sh          # env: CPUS=16 NAME=cticp_build IMAGE=flowgs:latest
```

The script runs the docker image `flowgs:latest` (python 3.11, gcc 11, cmake 3.30) as the current user, with the
repo mounted at `/cticp/src`. It builds three things:

1. The upstream superbuild in `external/` (glog 0.5.0, Eigen 3.3.7, Ceres 2.0.0 shared, yaml-cpp 0.6.3), into
   `cmake-build-Release/external/install/Release`. The top-level build is serial, as in `ct_icp_build.sh`.
2. pybind11 2.13.6, installed with pip into `cmake-build-Release/pylib`. This is the same version as the original build.
3. `libCT_ICP.a` and `cticp_py` -> `cmake-build-Release/src/cticp_py.cpython-311-x86_64-linux-gnu.so`.

The deps need network access (git clones) on the first build.

## Use from svslam

`svslam/tracker.py:load_cticp(root="/cticp")` preloads `libglog.so.0` and `libceres.so.2` from
`<root>/src/cmake-build-Release/external/install/Release`, then imports `cticp_py` from
`<root>/src/cmake-build-Release/src`. The launchers mount `-v $H/ext/cticp_rt:/cticp:ro`, so clone this branch to
`$H/ext/cticp_rt/src` and build it there (the build-tree RPATHs point to `/cticp/src/...`). The default config is
`/cticp/src/robust_driving_config.yaml`.

Smoke test:

```bash
docker run --rm -u $(id -u):$(id -g) -v $PWD:/cticp/src:ro --entrypoint python flowgs:latest /cticp/src/svslam/smoke_test.py
```

## Caveats

- **Reconstructed parts.** The default values of the reconstructed state are `GetRtSolver()=0` (Ceres),
  `GetMapUpdate()=true` and zeroed `GnCheck`/`IcpProf`. These defaults are set in `ct_icp.cpp` (original), not in
  the headers. The reconstructed header only declares types and accessors, so it should not change numerics. One
  exception: if the original `GnCheck`/`IcpProf` had different field types (for example int instead of long), the
  logged counters would differ, but the poses would not.
- **Build flags.** The original module's build flags (the lost build script) are unknown. This build uses CMake
  Release (`-O3 -DNDEBUG`) and pybind11's defaults (LTO, hidden visibility). Different optimisation flags or library
  versions can change floating-point results slightly. Ceres links whatever BLAS/LAPACK it finds in the image;
  svslam preloads `/opt/conda/lib/libopenblas.so.0`.
- **What was verified.** It builds. The smoke test on synthetic scans gives the same pose with the native hook as
  without a hook (bit-identical), and GN vs Ceres agree to about 1e-4 m. It has not been re-validated against the
  original module on KITTI/Oxford: the saved reference runs (`runs/k07_*`, `runs/oq_*`) were empty after the
  recovery.
