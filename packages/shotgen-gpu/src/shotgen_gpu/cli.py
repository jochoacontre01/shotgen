import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from shotgen.io import SegyIO
from shotgen.models import resample_velocity_model
from shotgen.sampleshot import (
    ShotRecord,
    _find_assets_dir,
    load_bpsalt,
    load_marmousi,
    load_overthrust,
    load_sigsbee,
)
from shotgen.utils import resolve_simulation_output_dir

from shotgen_gpu.config import configure_devito_device
from shotgen_gpu.engine.rtm import ReverseTimeMigration
from shotgen_gpu.engine.solver import AcousticWaveSolverWrapper


def _load_velocity_model(cfg: dict):
    """
    Parses the velocity model from the configuration dictionary.
    Supports benchmark model string names ('marmousi', 'bpsalt', 'overthrust', 'sigsbee')
    as well as file path strings (.segy, .sgy, .npy).
    Automatically resamples the model to target dx and dz specified in config if different from original.
    """
    vel_spec = cfg.get("velocity_model") or cfg.get("vel_file") or cfg.get("vel_model") or cfg.get("model")

    target_dx = cfg.get("dx")
    target_dz = cfg.get("dz")
    if target_dx is not None:
        target_dx = float(target_dx)
    if target_dz is not None:
        target_dz = float(target_dz)

    default_dx = float(target_dx) if target_dx is not None else 10.0
    default_dz = float(target_dz) if target_dz is not None else 10.0
    default_nx = int(cfg.get("nx", 100))
    default_nz = int(cfg.get("nz", 100))

    if isinstance(vel_spec, (str, Path)):
        spec_str = str(vel_spec).strip()
        name_lower = spec_str.lower()
        benchmark_map = {
            "marmousi": load_marmousi,
            "bpsalt": load_bpsalt,
            "overthrust": load_overthrust,
            "sigsbee": load_sigsbee,
        }

        candidate = Path(spec_str)
        filepath = candidate if candidate.is_file() else None

        if filepath is None and name_lower in benchmark_map:
            res = benchmark_map[name_lower]()
            if isinstance(res, tuple) and len(res) >= 2:
                vel = res[0]
                meta = res[1] if isinstance(res[1], dict) else {}
            else:
                vel = res
                meta = {}

            dx_orig = float(meta.get("dx", default_dx))
            dz_orig = float(meta.get("dz", default_dz))

            if target_dx is not None or target_dz is not None:
                vel, nx_new, nz_new, dx_out, dz_out = resample_velocity_model(
                    vel, dx_orig, dz_orig, target_dx=target_dx, target_dz=target_dz
                )
                return vel, nx_new, nz_new, dx_out, dz_out

            nx_val, nz_val = vel.shape
            return vel, nx_val, nz_val, dx_orig, dz_orig

        if filepath is None:
            assets_dir = _find_assets_dir()
            if (assets_dir / spec_str).is_file():
                filepath = assets_dir / spec_str
            else:
                for ext in [".segy", ".sgy", ".npy", ".bin"]:
                    if candidate.with_suffix(ext).is_file():
                        filepath = candidate.with_suffix(ext)
                        break
                    if (assets_dir / f"{spec_str}{ext}").is_file():
                        filepath = assets_dir / f"{spec_str}{ext}"
                        break
                if filepath is None and assets_dir.is_dir():
                    for f in assets_dir.iterdir():
                        if f.is_file() and f.stem.lower() == name_lower:
                            filepath = f
                            break

        if filepath is not None and filepath.is_file():
            if filepath.suffix.lower() in [".segy", ".sgy"]:
                vel, dx_m, dz_m = SegyIO.read_model(str(filepath), verbose=False)
                if target_dx is not None or target_dz is not None:
                    vel, nx_new, nz_new, dx_out, dz_out = resample_velocity_model(
                        vel, dx_m, dz_m, target_dx=target_dx, target_dz=target_dz
                    )
                    return vel, nx_new, nz_new, dx_out, dz_out

                nx_val, nz_val = vel.shape
                return vel, nx_val, nz_val, dx_m, dz_m
            elif filepath.suffix.lower() == ".npy":
                vel = np.load(str(filepath))
                dx_orig = float(cfg.get("dx_orig", default_dx))
                dz_orig = float(cfg.get("dz_orig", default_dz))
                if target_dx is not None or target_dz is not None:
                    vel, nx_new, nz_new, dx_out, dz_out = resample_velocity_model(
                        vel, dx_orig, dz_orig, target_dx=target_dx, target_dz=target_dz
                    )
                    return vel, nx_new, nz_new, dx_out, dz_out

                nx_val, nz_val = vel.shape
                return vel, nx_val, nz_val, dx_orig, dz_orig

        raise FileNotFoundError(f"Velocity model file or benchmark '{vel_spec}' not found.")

    # Fallback synthetic model
    v_base = float(cfg.get("v_base", 2500.0))
    vel = v_base * np.ones((default_nx, default_nz), dtype=np.float32)
    vel[:, default_nz // 2:] = v_base + 500.0
    return vel, default_nx, default_nz, default_dx, default_dz



def main():
    parser = argparse.ArgumentParser(description="shotgen-gpu: Devito/OpenACC wavefield propagation & RTM CLI")
    parser.add_argument("--config", "-c", type=str, default=None, help="Path to JSON configuration file")
    parser.add_argument("--cli", action="store_true", help="Display the first shot record on the terminal using chafa after simulation")
    parser.add_argument("-v", "--verbose", action="store_true", help="Display GPU runtime and verbose simulation output when complete")
    parser.add_argument("--estimate-time", action="store_true", help="Estimate GPU runtime and VRAM usage for the config and exit (dry-run)")
    parser.add_argument("--calibrate", action="store_true", help="Run a quick synthetic GPU benchmark to calibrate runtime estimates and save to calibration.json")
    parser.add_argument("--t-start", type=float, default=None, help="Start time of migration window in ms (suppresses early-time direct arrivals)")
    parser.add_argument("--t-end", type=float, default=None, help="End time of migration window in ms")
    parser.add_argument("--t-taper", type=float, default=None, help="Cosine taper duration in ms at window edges (default: 50.0 ms)")
    parser.add_argument("--source-wavelet-mode", type=str, default=None, choices=["ricker", "impulse", "inverse"], help="Forward RTM source wavelet mode (default: ricker)")
    parser.add_argument("--wavelet-epsilon", type=float, default=None, help="Tikhonov water-level stabilization parameter for inverse wavelet (default: 1e-2)")
    parser.add_argument("--wavelet-f-max", type=float, default=None, help="Upper bandpass frequency cutoff in Hz for inverse wavelet taper")
    parser.add_argument("--wavelet-f-min", type=float, default=None, help="Lower bandpass frequency cutoff in Hz for inverse wavelet taper (default: 0.4 * f0)")
    parser.add_argument("--cmap", type=str, default=None, help="Colormap for terminal/plot visualization (e.g. seismic, viridis, turbo)")
    args = parser.parse_args()

    if args.calibrate:
        from shotgen_gpu.estimator import run_calibration
        run_calibration(device="auto", verbose=args.verbose)
        return

    if not args.config:
        parser.error("the following arguments are required: --config/-c (unless --calibrate is used)")

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Configuration file not found at {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path, "r") as f:
        cfg = json.load(f)

    if args.estimate_time:
        from shotgen_gpu.estimator import estimate_runtime, format_estimate_report
        estimate = estimate_runtime(cfg)
        print(format_estimate_report(estimate))
        return

    verbose_enabled = args.verbose or cfg.get("verbose", False)

    device = cfg.get("device", "auto")
    configured_device = configure_devito_device(device, verbose=verbose_enabled)
    print(f"[shotgen-gpu CLI] Configured device: {configured_device.upper()}")

    task_type = cfg.get("task", "simulation")

    cli_enabled = args.cli or cfg.get("cli", False)

    if task_type == "simulation":
        _run_simulation_cli(cfg, cli_enabled=cli_enabled, verbose=verbose_enabled, config_file=config_path, cmap=args.cmap)
    elif task_type == "rtm":
        _run_rtm_cli(cfg, verbose=verbose_enabled, config_file=config_path, args=args)
    else:
        print(f"Error: Unknown task type '{task_type}' in config", file=sys.stderr)
        sys.exit(1)


def _parse_val(val, default, val_type=float):
    if val is None or (isinstance(val, str) and val.strip().lower() in ("none", "null")):
        return default
    return val_type(val)


def _run_simulation_cli(cfg: dict, cli_enabled: bool = False, verbose: bool = False, config_file: str | Path | None = None, cmap: str | None = None):
    t_start = time.time()
    if config_file is None:
        config_file = cfg.get("config_file") or cfg.get("_config_path")
    vel, nx, nz, dx, dz = _load_velocity_model(cfg)

    n_sources = _parse_val(cfg.get("n_sources"), 2, int)
    n_receivers = _parse_val(cfg.get("n_receivers"), 10, int)
    f0 = _parse_val(cfg.get("f0"), 25.0, float)
    ms = _parse_val(cfg.get("ms", cfg.get("ntime")), 300.0, float)
    fd_order = _parse_val(cfg.get("fd_order"), 4, int)
    n_damping = _parse_val(cfg.get("n_damping"), 40, int)
    smooth = _parse_val(cfg.get("smooth"), 5.0, float)
    origin = tuple(cfg.get("origin", [0.0, 0.0]))
    src_origin = tuple(cfg.get("src_origin", [0.0, 0.0]))
    rec_origin = tuple(cfg.get("rec_origin", [0.0, 0.0]))
    group_offset = _parse_val(cfg.get("group_offset"), 1.0, float)
    shot_offset = _parse_val(cfg.get("shot_offset"), 1.0, float)
    gather = cfg.get("gather", "cmp")
    meters_per_cell = _parse_val(cfg.get("meters_per_cell"), 1.0, float)
    snr = _parse_val(cfg.get("snr"), None, float)
    fs_ms = _parse_val(cfg.get("fs_ms"), None, float)

    float_type_str = str(cfg.get("float_type", "float32")).lower()
    float_type = np.float64 if "64" in float_type_str else np.float32

    # Crop model if max_size is specified
    max_size = cfg.get("max_size")
    if max_size is not None:
        max_x, max_z = float(max_size[0]), float(max_size[1])
        model_len_x = vel.shape[0] * dx
        model_len_z = vel.shape[1] * dz
        if max_z > model_len_z and max_x <= model_len_z and max_z <= model_len_x:
            max_x, max_z = max_z, max_x
        x_start = max(0, min(int(np.round(origin[0] / dx)), vel.shape[0]))
        x_end = max(x_start, min(x_start + int(np.round(max_x / dx)), vel.shape[0]))
        z_start = max(0, min(int(np.round(origin[1] / dz)), vel.shape[1]))
        z_end = max(z_start, min(z_start + int(np.round(max_z / dz)), vel.shape[1]))
        if x_end > x_start and z_end > z_start:
            vel = vel[x_start:x_end, z_start:z_end]
            nx = vel.shape[0]
            nz = vel.shape[1]

    # Honor src_origin and rec_origin as absolute physical positions

    if "sources" in cfg and cfg["sources"] is not None:
        sources = np.array(cfg["sources"], dtype=float_type)
    else:
        sources = None

    if "receivers" in cfg and cfg["receivers"] is not None:
        receivers = np.array(cfg["receivers"], dtype=float_type)
    else:
        receivers = None

    shot_rec = ShotRecord(
        nx=nx,
        nz=nz,
        dx=dx,
        dz=dz,
        n_receivers=n_receivers,
        n_sources=n_sources,
        f0=f0,
        src_origin=src_origin,
        rec_origin=rec_origin,
        origin=origin,
        meters_per_cell=meters_per_cell,
        fd_order=fd_order,
        n_damping=n_damping,
        gather=gather,
        group_offset=group_offset,
        shot_offset=shot_offset,
        smooth=smooth,
        snr=snr,
        engine="devito",
        float_type=float_type,
        device=cfg.get("device", "auto"),
        fs_ms=fs_ms,
        verbose=verbose,
        config_file=config_file,
    )
    shot_rec.set_model(vel)

    if sources is not None:
        shot_rec.sources = sources
    else:
        sources = shot_rec.sources

    if receivers is not None:
        shot_rec.recs = receivers
    else:
        receivers = shot_rec.recs

    # Display velocity model before starting simulation if cli is enabled
    if cli_enabled:
        shot_rec.show_model(cli=True)

    solver = AcousticWaveSolverWrapper(
        nx=nx,
        nz=nz,
        dx=dx,
        dz=dz,
        vel=vel,
        sources=sources,
        receivers=receivers,
        f0=f0,
        origin=origin,
        fd_order=fd_order,
        n_damping=n_damping,
        smooth=smooth,
        device=cfg.get("device", "auto"),
        float_type=float_type,
        verbose=verbose,
    )

    shot_run, _us, wavelet = solver.run(ms=ms, save_wavefield=cfg.get("save_wavefield", False))

    cfg.update({
        "nx": nx,
        "nz": nz,
        "dx": dx,
        "dz": dz,
        "n_sources": n_sources,
        "n_receivers": n_receivers,
        "f0": f0,
        "ms": ms,
        "snr": snr,
        "fs_ms": fs_ms,
        "group_offset": group_offset,
        "shot_offset": shot_offset,
        "gather": gather,
        "smooth": smooth,
        "fd_order": fd_order,
        "n_damping": n_damping,
        "meters_per_cell": meters_per_cell,
    })
    output_dir = resolve_simulation_output_dir(cfg, default_base_dir="data")
    output_dir.mkdir(parents=True, exist_ok=True)

    n_rec_actual = receivers.shape[1] if receivers.ndim == 3 else len(receivers)
    n_src_actual = len(sources)

    shot_rec.n_receivers = n_rec_actual
    shot_rec.n_sources = n_src_actual
    shot_rec.v0 = gaussian_filter(vel, sigma=smooth)
    shot_rec.shot_run = shot_run

    if snr is not None:
        shot_rec.apply_noise(snr=snr)
        shot_run = shot_rec.shot_run

    if fs_ms is not None and fs_ms > 0:
        new_nt = int(np.round(ms / fs_ms)) + 1
        t_orig = np.linspace(0, ms, shot_run.shape[-1])
        t_new = np.linspace(0, ms, new_nt)
        from scipy.interpolate import interp1d
        f_interp = interp1d(t_orig, shot_run, axis=-1, kind="linear", fill_value="extrapolate")
        resampled_shot_run = f_interp(t_new).astype(shot_run.dtype)
        del shot_run
        import gc
        gc.collect()
        shot_run = resampled_shot_run
        shot_rec.shot_run = shot_run

    shot_rec.sources = sources
    shot_rec.recs = receivers
    shot_rec.src = wavelet
    shot_rec.time_vector = np.linspace(0, ms / 1000.0, shot_run.shape[-1])
    shot_rec.save_shot(str(output_dir), config_file=config_file)

    t_elapsed = time.time() - t_start
    print(f"[shotgen-gpu CLI] Wavefield simulation complete! SEGY and metadata HDF5 written to: {output_dir}")
    if verbose:
        print(f"[shotgen-gpu CLI] GPU runtime: {t_elapsed:.3f} s")

    if cli_enabled:
        shot_kwargs = {"cli": True, "source_idx": 0}
        if cmap is not None:
            shot_kwargs["cmap"] = cmap
        shot_rec.show_shot(**shot_kwargs)



def _run_rtm_cli(cfg: dict, verbose: bool = False, config_file: str | Path | None = None, args: argparse.Namespace | None = None):
    t_start = time.time()
    if config_file is None:
        config_file = cfg.get("config_file") or cfg.get("_config_path")
    dataset_dir = cfg.get("dataset_dir")
    nbl = cfg.get("nbl", 40)
    space_order = cfg.get("space_order", 4)
    device = cfg.get("device", "auto")

    t_mig_start = getattr(args, "t_start", None) if args is not None else None
    if t_mig_start is None:
        t_mig_start = cfg.get("t_start", cfg.get("t_mig_start"))
    if t_mig_start is not None:
        t_mig_start = float(t_mig_start)

    t_mig_end = getattr(args, "t_end", None) if args is not None else None
    if t_mig_end is None:
        t_mig_end = cfg.get("t_end", cfg.get("t_mig_end"))
    if t_mig_end is not None:
        t_mig_end = float(t_mig_end)

    t_mig_taper = getattr(args, "t_taper", None) if args is not None else None
    if t_mig_taper is None:
        t_mig_taper = cfg.get("t_taper", 50.0)
    if t_mig_taper is not None:
        t_mig_taper = float(t_mig_taper)

    source_wavelet_mode = getattr(args, "source_wavelet_mode", None) if args is not None else None
    if source_wavelet_mode is None:
        source_wavelet_mode = _parse_val(cfg.get("source_wavelet_mode"), "ricker", str)

    wavelet_epsilon = getattr(args, "wavelet_epsilon", None) if args is not None else None
    if wavelet_epsilon is None:
        wavelet_epsilon = _parse_val(cfg.get("wavelet_epsilon"), 1e-2, float)
    else:
        wavelet_epsilon = float(wavelet_epsilon)

    wavelet_f_max = getattr(args, "wavelet_f_max", None) if args is not None else None
    if wavelet_f_max is None:
        wavelet_f_max = _parse_val(cfg.get("wavelet_f_max"), None, float)
    else:
        wavelet_f_max = float(wavelet_f_max)

    wavelet_f_min = getattr(args, "wavelet_f_min", None) if args is not None else None
    if wavelet_f_min is None:
        wavelet_f_min = _parse_val(cfg.get("wavelet_f_min"), None, float)
    else:
        wavelet_f_min = float(wavelet_f_min)
    wavelet_taper_fraction = _parse_val(cfg.get("wavelet_taper_fraction"), 0.2, float)

    rtm = ReverseTimeMigration(
        dataset_dir=dataset_dir,
        nbl=nbl,
        space_order=space_order,
        device=device,
        verbose=verbose,
        t_start=t_mig_start,
        t_end=t_mig_end,
        t_taper=t_mig_taper,
        source_wavelet_mode=source_wavelet_mode,
        wavelet_epsilon=wavelet_epsilon,
        wavelet_f_max=wavelet_f_max,
        wavelet_f_min=wavelet_f_min,
        wavelet_taper_fraction=wavelet_taper_fraction,
    )
    image = rtm.run(save_wavefield=False)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(cfg.get("output_dir", "data/gpu_rtm_output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{timestamp}_rtm_image.npy"
    np.save(out_file, image)
    if config_file:
        cfg_p = Path(config_file)
        if cfg_p.is_file():
            dest = output_dir / cfg_p.name
            if cfg_p.resolve() != dest.resolve():
                shutil.copy2(cfg_p, dest)
    t_elapsed = time.time() - t_start
    print(f"[shotgen-gpu CLI] RTM complete! Image written to: {out_file}")
    if verbose:
        print(f"[shotgen-gpu CLI] GPU runtime: {t_elapsed:.3f} s")


if __name__ == "__main__":
    main()

