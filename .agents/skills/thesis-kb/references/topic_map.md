# Topic Organization Map

Entries in `../../munmscthesis/notes/code_kb/` are organized purely by **topic** (not hardcoded to tentative thesis chapter filenames). New topic MOCs can be added to `notes/code_kb/topics/` whenever the research expands.

| `shotgen` Subsystem / Path Patterns | Topic MOC | Scope |
| :--- | :--- | :--- |
| `packages/shotgen-gpu/engine/` (non-RTM), `sampleshot.py`, wavelets, dispersion, CFL | `[[wave_simulation]]` | Forward acoustic wave modeling, Ricker wavelet bandwidth, grid dispersion, absorbing boundaries |
| `packages/shotgen-core/migration/rtm*`, `packages/shotgen-gpu/engine/rtm*`, `examples/rtm*` | `[[rtm]]` | Reverse Time Migration, random boundaries, cross-correlation / illumination imaging conditions, top-model artifacts |
| `packages/shotgen-core/migration/kirchhoff*`, `examples/kirchhoff*`, FMM traveltimes | `[[kirchhoff]]` | Kirchhoff PSDM, Fast Marching Method traveltimes, active-window caching, migration aperture & weights |
| `packages/shotgen-core/models.py`, `scripts/fpb_velmodel*`, `examples/configs/` | `[[velocity_models]]` | Geological velocity models, depth compaction & slowness discretization, synthetic & real (FPB / CA30009) models |
| `runner.py`, GPU VRAM/runtime estimator, OpenMP/OpenACC isolation, `io/segy`, `pylogger.py`, `check_config.py`, video | `[[hpc_and_engineering]]` | Computational cost modeling, GPU/CPU runtime & memory isolation, SEG-Y/HDF5 I/O, visualization & reproducibility |
