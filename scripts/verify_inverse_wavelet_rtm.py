"""
Quick verification script comparing cross-correlation RTM with three forward source wavelets:
  1. 'ricker'  - standard Ricker source wavelet (autocorrelation)
  2. 'impulse' - unit impulse aligned to Ricker peak delay t0
  3. 'inverse' - Tikhonov-stabilized inverse (whitening) wavelet

Runs both:
  - 1D wavelet cross-correlation analysis (FWHM main-lobe width, sidelobe ratio, spectrum flatness)
  - Small 2D synthetic two-layer RTM comparison (sized for CPU-only laptops like i5-1155G7,
    and automatically uses CUDA/OpenACC when available via device='auto').

Note: Uses stdlib logging (never imports shotgen-core) to preserve strict process isolation
with shotgen-gpu per AGENTS.md.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import laplace
from shotgen_gpu.engine.rtm import ReverseTimeMigration
from shotgen_gpu.engine.wavelet import analyze_wavelet_crosscorr, build_source_wavelet

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("verify_inverse_wavelet_rtm")


def _log_array_stats(name: str, arr: np.ndarray) -> None:
    arr = np.asarray(arr)
    logger.info(
        "Array '%s' stats - Shape: %s, Dimensions: %d, Min: %.6g, Max: %.6g, Mean: %.6g, Dtype: %s",
        name,
        arr.shape,
        arr.ndim,
        float(np.min(arr)),
        float(np.max(arr)),
        float(np.mean(arr)),
        arr.dtype,
    )


def run_1d_wavelet_comparison(
    f0: float = 20.0,
    dt: float = 0.001,
    nt: int = 600,
    epsilon: float = 1e-2,
    f_max: float = 40.0,
):
    """Compare 1D cross-correlations of ricker, impulse, and inverse wavelets against reference Ricker."""
    t0 = 1.0 / f0
    t = np.arange(nt, dtype=np.float64) * dt
    r = np.pi * f0 * (t - t0)
    ref = (1.0 - 2.0 * r**2) * np.exp(-r**2)

    results = {}
    logger.info(
        "=== 1D Cross-Correlation Verification (f0=%.1f Hz, dt=%.2f ms, eps=%.1e, f_max=%.1f Hz) ===",
        f0,
        dt * 1e3,
        epsilon,
        f_max,
    )
    for mode in ("ricker", "impulse", "inverse"):
        wav, _ = build_source_wavelet(ref, dt=dt, mode=mode, epsilon=epsilon, f_max=f_max, f0=f0)
        metrics = analyze_wavelet_crosscorr(ref, wav, dt=dt, f0=f0, f_max=f_max)
        results[mode] = {"wavelet": wav, "metrics": metrics}
        logger.info(
            "  %-8s | peak_lag=%+6.2f ms | FWHM=%6.2f ms | sidelobe_ratio=%.3f | spectral_flatness=%.3f",
            mode,
            metrics["peak_lag_ms"],
            metrics["fwhm_ms"],
            metrics["sidelobe_ratio"],
            metrics["spectral_flatness"],
        )
    return t, ref, results


def _measure_contiguous_main_lobe_width(trace_abs: np.ndarray, peak_idx: int) -> int:
    """Measure contiguous cell width where |trace| >= 0.5 * peak around peak_idx."""
    half_peak = 0.5 * float(trace_abs[peak_idx])
    left = peak_idx
    while left > 0 and trace_abs[left - 1] >= half_peak:
        left -= 1
    right = peak_idx
    while right < len(trace_abs) - 1 and trace_abs[right + 1] >= half_peak:
        right += 1
    return right - left + 1


def run_2d_synthetic_rtm_comparison(
    device: str = "auto",
    epsilon: float = 1e-2,
    f_max: float = 40.0,
    f0: float = 20.0,
):
    """
    Run a lightweight 2D two-layer synthetic RTM comparison across all three source modes.

    Geometry places a reflector at z_ref_idx = 20 (100 m depth for dz = 5 m, zero-offset
    two-way reflection + Ricker peak delay ~150 ms, well inside tn = 360 ms).
    """
    nbl = 20
    nx, nz = 50, 50
    dx, dz = 5.0, 5.0
    z_ref_idx = 20  # 100 m depth
    vp = 2000.0 * np.ones((nx, nz), dtype=np.float32)
    vp[:, z_ref_idx:] = 2800.0
    _log_array_stats("synthetic_vp", vp)

    logger.info(
        "=== 2D Synthetic RTM Verification (grid=%dx%d, z_ref=%d, dx=%.1fm, f0=%.1fHz, eps=%.1e, f_max=%.1fHz, device=%s) ===",
        nx,
        nz,
        z_ref_idx,
        dx,
        f0,
        epsilon,
        f_max,
        device,
    )

    images = {}
    z_search_lo = max(6, z_ref_idx - 6)
    z_search_hi = min(nz - 2, z_ref_idx + 7)

    for mode in ("ricker", "impulse", "inverse"):
        logger.info("--- Running 2D RTM mode='%s' ---", mode)
        rtm = ReverseTimeMigration(
            vp=vp,
            n_sources=20, #3
            n_receivers=40, #13
            origin=(0.0, 0.0),
            spacing=(dx, dz),
            nbl=nbl,
            t0=0.0,
            tn=360.0,
            f0=f0,
            smooth_sigma=3.0,
            space_order=4,
            device=device,
            source_wavelet_mode=mode,
            wavelet_epsilon=epsilon,
            wavelet_f_max=f_max if mode == "inverse" else None,
        )
        # Use exact overburden migration velocity so the 2-layer reflector focuses cleanly at z_ref_idx
        rtm.v0[:] = 2.0
        rtm.model0.vp.data[:] = 2.0

        img = rtm.run(save_wavefield=False)
        lap_img = laplace(img)[nbl:-nbl, nbl:-nbl]
        images[mode] = lap_img
        _log_array_stats(f"rtm_laplace_{mode}", lap_img)

        # Measure vertical reflector localization, contiguous FWHM width, and mean spatial frequency
        center_trace = lap_img[nx // 2, :]
        center_abs = np.abs(center_trace)
        z_peak = z_search_lo + int(np.argmax(center_abs[z_search_lo:z_search_hi]))
        peak_val = float(center_abs[z_peak])
        width_cells = _measure_contiguous_main_lobe_width(center_abs, z_peak)
        win = center_trace[z_search_lo:z_search_hi]
        spec = np.abs(np.fft.rfft(win))
        kz = np.fft.rfftfreq(len(win), d=dz)
        mean_kz = float(np.sum(kz * spec) / (np.sum(spec) + 1e-30)) * 1e3
        logger.info(
            "  %-8s | reflector_peak_z=%d (true=%d) | max_abs=%.3e | main_lobe_cells=%d | mean_kz=%.2f cyc/km",
            mode,
            z_peak,
            z_ref_idx,
            peak_val,
            width_cells,
            mean_kz,
        )

    return vp, images


def save_comparison_plot(output_path: Path, results_1d: dict, images_2d: dict, f_max: float):
    """Save a 2x3 diagnostic comparison figure (1D cross-correlations & 2D RTM images)."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), dpi=150)

    # Row 0: 1D cross-correlations (zoomed around zero lag)
    for col, mode in enumerate(("ricker", "impulse", "inverse")):
        m = results_1d[mode]["metrics"]
        lags_ms = m["lags_s"] * 1e3
        mask = np.abs(lags_ms) <= 100.0
        axes[0, col].plot(lags_ms[mask], m["crosscorr_norm"][mask], lw=1.5)
        axes[0, col].axvline(0.0, color="k", ls="--", lw=0.8, alpha=0.6)
        axes[0, col].set_title(
            f"1D CC: {mode}\nFWHM={m['fwhm_ms']:.1f}ms, SL={m['sidelobe_ratio']:.2f}, Flat={m['spectral_flatness']:.2f}"
        )
        axes[0, col].set_xlabel("Lag (ms)")
        axes[0, col].set_ylabel("Normalized Amplitude")
        axes[0, col].grid(True, alpha=0.3)

    # Row 1: 2D Laplacian-filtered RTM images
    for col, mode in enumerate(("ricker", "impulse", "inverse")):
        img = images_2d[mode]
        vmax = float(np.percentile(np.abs(img), 99.0)) + 1e-12
        axes[1, col].imshow(img.T, cmap="seismic", aspect="auto", vmin=-vmax, vmax=vmax)
        title = f"2D RTM ({mode}, f_max={f_max:.0f}Hz)" if mode == "inverse" else f"2D RTM ({mode})"
        axes[1, col].set_title(title)
        axes[1, col].set_xlabel("X grid index")
        axes[1, col].set_ylabel("Z grid index")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved verification comparison plot to: %s", output_path)


def main():
    parser = argparse.ArgumentParser(description="Verify stabilized inverse wavelet RTM vs Ricker and Impulse.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Execution device")
    parser.add_argument("--epsilon", type=float, default=1e-2, help="Tikhonov stabilization epsilon")
    parser.add_argument("--f-max", type=float, default=55.0, help="Upper bandpass frequency (Hz) for inverse wavelet")
    parser.add_argument("--f0", type=float, default=20.0, help="Reference Ricker dominant frequency (Hz)")
    parser.add_argument("--save-plot", type=str, default=None, help="Optional path to save comparison PNG")
    args = parser.parse_args()

    _, _, results_1d = run_1d_wavelet_comparison(f0=args.f0, epsilon=args.epsilon, f_max=args.f_max)
    _, images_2d = run_2d_synthetic_rtm_comparison(
        device=args.device, epsilon=args.epsilon, f_max=args.f_max, f0=args.f0
    )

    if args.save_plot:
        save_comparison_plot(Path(args.save_plot), results_1d, images_2d, f_max=args.f_max)


if __name__ == "__main__":
    main()
