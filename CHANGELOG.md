# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-02

### Overview
**Shotgen 2.0.0** is a major release encompassing **226 commits** since `v1.0.0` (Apr–Dec 2026). It introduces a two-package monorepo architecture isolating CPU and NVIDIA OpenACC GPU runtimes, native Kirchhoff PSDM and Reverse Time Migration (RTM) engines, standardized SEG-Y/HDF5 dataset storage, wavefield video animations, GPU runtime/VRAM estimation, unified logging with provenance tracking, and a comprehensive pytest + Ruff quality gate.

### Breaking Changes & Architecture
- **Two-Package Monorepo Split**: Restructured the legacy monolithic `shotgen/` package into `packages/shotgen-core` (CPU/PyTorch/Deepwave/Kirchhoff/I/O) and `packages/shotgen-gpu` (Devito/OpenACC/NVHPC stencils), eliminating GNU `libgomp` vs. NVIDIA `libnvomp` symbol collisions and CUDA deadlocks.
- **Directory-Based SEG-Y Dataset Persistence**: Replaced legacy single-file HDF5 shot persistence with structured dataset directories (`traces.segy`, `velocity_model.segy`, `smooth_velocity.segy`, `metadata.h5`, and auto-copied config files), and removed redundant `simulation_results.h5` outputs.
- **Compact `MAX_PATH`-Safe Dataset Naming**: Enforced deterministic, compact simulation directory names (`<model>_<gather>_<nsrc>s_<nrec>r_<f0>hz_<hash8>`, `<= 64` chars) to prevent Windows 260-character path overflows.
- **Cross-Platform Repo Layout**: Renamed `aux/` to `scripts/` for Windows/Linux compatibility, moved `LoadShot` to `LoadShotRecord`, isolated synthetic model generation into `shotgen.models`, and removed deprecated root/legacy scripts and binary artifacts.
- **SNR Noise Parameter**: Replaced `noise_scale` with a per-trace `snr` parameter in `ShotRecord` and CLI/config parsers.

### Added
- **GPU Offloading & Performance (`shotgen-gpu`)**:
  - Automatic CPU/CUDA device detection and explicit `device="cpu"` / `"gpu"` / `"auto"` selection across simulation and migration APIs.
  - `PureNvidiaCompiler` for Devito OpenACC JIT compilation with `nvc++` on NVIDIA GPUs (Linux / WSL2) with graceful CPU fallback.
  - **GPU Runtime & VRAM Estimator (`--estimate-time`, `--calibrate`)**: Dry-run runtime and memory estimation with local hardware calibration (`calibration.json`).
  - Subprocess isolation runner (`shotgen.runner`) and dedicated `shotgen` / `shotgen-gpu` CLIs with `-v`/`--verbose`, `--fs-ms`, and JSON/YAML configuration support.
- **Seismic Migration (Kirchhoff PSDM & RTM)**:
  - **Kirchhoff Pre-Stack Depth Migration (`KirchhoffMigration`)**: Fast Marching Method (`skfmm`) traveltimes, multicore `multiprocessing` execution, active-window lifecycle caching, in-place stacking, wavelet peak-delay phase correction, and Laplace-filtered output saving.
  - **Native Data-Driven Reverse Time Migration (`ReverseTimeMigration`)**: Direct SEG-Y dataset loading, random boundary conditions with smooth velocity transitions, **time windowing with cosine tapering** (`--t-start`, `--t-end`, `--t-taper`), source subset selection (`-n`, `-s`), and per-source contribution debugging (`examples/rtm_debug_sources.py`).
- **Forward Modeling, Models & I/O**:
  - `SegyIO` utility with fast memory-mapped / vectorized SEG-Y reading, spatial header injection (`dx`, `dz`, `SourceGroupScalar`), and `npy_to_segy` converter (`scripts/npy_to_segy.py`).
  - Benchmark velocity model loaders (BP 2004 Salt, SEG/EAGE Overthrust, Marmousi, Sigsbee2A) with physical-coordinate (`dx`, `dz`, `origin`) tracking, `max_size` cropping, `decimate`, and `fs_ms` resampling.
  - Flemish Pass Basin velocity modeling pipeline (`scripts/fpb_velmodel.py`) with 35 km depth extension, Moho layer, PCHIP horizon interpolation, horizon-guided discretization, de-trended compaction, and slowness discretization.
  - Configuration sanity checker (`scripts/check_config.py`) for validating simulation configs before execution.
- **Visualization, Animations & CLI**:
  - Wavefield propagation MP4 video generation (`generate_video`, `examples/wavefield_animation.py`, `examples/rtm_wavefield_animation.py`) using `FuncAnimation` + FFmpeg with transparent-center diverging colormaps (`make_transparent_diverging_cmap`).
  - **`--cmap` CLI Flag & Non-Gray Defaults**: Added `--cmap` across all plotting scripts, examples, and CLIs with `resolve_cmap` supporting Matplotlib and `cmocean` colormaps, replacing legacy `"gray"`/`"grey"` defaults.
  - Standardized Matplotlib styling (`setup_matplotlib_style`), `cmocean.cm.balance_r` + `TwoSlopeNorm` migration plots, and headless `--cli` terminal preview support (`chafa`).
- **Logging, Provenance & Developer Tooling**:
  - Centralized `pylogger` with `TqdmLoggingHandler`, `log_array_stats`, dataset-local timestamped log files (`%Y%m%d_%H%M%S_<script>.log`), code version + invocation command headers, and read-only `/tmp` fallback.
  - Comprehensive pytest suite (**111 tests**) covering I/O, spatial headers, migration, RTM time windowing, GPU estimator, directory naming, CLI flags, and headless matplotlib execution.
  - Ruff linter enforcement and `.githooks` (`pre-commit` auto-fix; `pre-push` runs Ruff on all branches and full `pytest tests/` when pushing to `main`).

### Fixed
- Resolved OpenACC `nvc++` JIT crashes, `libgomp` symbol interposition collisions, and GPU main-thread execution deadlocks.
- Fixed Kirchhoff migration phase shift by accounting for wavelet peak delay and corrected physical coordinate scaling for non-zero origins in both Kirchhoff and RTM.
- Fixed RTM zero-amplitude artifacts on non-zero origins, `max_size` `[nx, nz]` axis ordering, unsigned sample-rate parsing in `plot_segy.py`, and plotting x-extent units in meters.
- Fixed `self.dt` updates on trace resampling, `snr=None` config parsing, and headless matplotlib backend hangs in CLI/CI environments.

**Full Changelog**: https://github.com/jochoacontre01/shotgen/compare/v1.0.0...v2.0.0

---

## [1.0.1] - 2026-07-28

### Overview & Architecture
This release restructures `shotgen` into a clean monorepo architecture, splitting core modeling/processing routines from GPU acceleration backends. It fixes severe symbol collisions (such as `libgomp` crashes) and PyTorch / Devito GPU execution deadlocks, enabling robust OpenACC GPU offloading on NVIDIA GPUs alongside flexible CPU simulation.

### Added
- **Monorepo Structure**: Split into `packages/shotgen-core` (core modeling, geometry, IO, migration) and `packages/shotgen-gpu` (GPU execution engines and compilers).
- **Explicit `device` Selection**: Added a unified `device="cpu"` / `device="gpu"` parameter across modeling and migration APIs (`ShotRecord`, `ReverseTimeMigration`, `KirchhoffMigration`).
- **NVIDIA Pure OpenACC JIT Compiler**: `PureNvidiaCompiler` in `shotgen-gpu` strips out `-mp` (OpenMP) and `-gpu=pinned` flags when calling `nvc++`, preventing GNU `libgomp` symbol collisions during Devito JIT compilation.
- **Lazy Symbol & Dependency Isolation**: Deferred PyTorch and Deepwave imports until GPU routines are explicitly called, avoiding premature initialization of conflicting CUDA/GOMP runtimes.

### Changed
- **Package Layout**: Relocated core code from `shotgen/` to `packages/shotgen-core/src/shotgen/` and GPU utilities to `packages/shotgen-gpu/src/shotgen_gpu/`.
- **Test Suite Updates**: Updated test fixtures to dynamically detect asset locations (e.g., `marine_overthrust_3d.segy`) and safely skip tests when optional benchmark datasets are missing. Explicitly specified `device="cpu"` in migration unit tests.

### Fixed
- **GPU Deadlock on Main Thread**: Resolved OpenACC IPC process deadlocks by executing GPU forward and migration tasks directly on the main thread rather than in child process pools.
- **OpenACC Compilation Crash**: Fixed Devito compiler flags for OpenACC targets using `nvc++` under Linux / WSL2 environments.

---

## Usage Examples

### 1. Acoustic Shot Simulation (CPU or GPU)
```python
import numpy as np
from shotgen import ShotRecord

# Velocity model dimensions
nx, nz = 200, 150
vp = 2000.0 * np.ones((nx, nz))
vp[:, 50:] = 2500.0  # 2-layer model

# Initialize ShotRecord with explicit device selection ("cpu" or "gpu")
shot_rec = ShotRecord(
    nx=nx,
    nz=nz,
    dx=10.0,
    dz=10.0,
    n_sources=1,
    n_receivers=100,
    f0=25.0,
    device="cpu",  # Use "gpu" for OpenACC acceleration on NVIDIA GPUs
    engine="devito"
)

shot_rec.set_model(vp)
data = shot_rec.run(ms=500)
print("Simulated shot data shape:", data.shape)
```

### 2. Reverse Time Migration (RTM)
```python
from shotgen import ReverseTimeMigration

# Initialize RTMsolver on CPU
rtm = ReverseTimeMigration(
    dataset_dir="data/sigsbee_dataset",
    nbl=20,
    space_order=4,
    device="cpu"
)

# Run migration for a specific shot
image = rtm.migrate_shot(shot_idx=0)
print("Migrated image shape:", image.shape)
```
