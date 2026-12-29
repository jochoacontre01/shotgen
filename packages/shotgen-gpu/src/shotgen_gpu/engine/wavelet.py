"""Stabilized inverse (whitening) source wavelet and dispersion diagnostics for RTM."""

from __future__ import annotations

import logging
import sys
import warnings
from typing import Any

import numpy as np

VALID_WAVELET_MODES = ("ricker", "impulse", "inverse")

# Minimum recommended points per wavelength (PPW) by FD spatial order
_MIN_PPW_BY_SPACE_ORDER = {
    2: 10.0,
    4: 5.0,
    6: 4.5,
}

# Conservative 2D acoustic CFL bounds (v_max * dt * sqrt(1/dx^2 + 1/dz^2)) by FD spatial order
_MAX_CFL_BY_SPACE_ORDER = {
    2: 1.0,
    4: 0.866,
    6: 0.810,
}


def _get_logger():
    if "shotgen.pylogger" in sys.modules:
        return sys.modules["shotgen.pylogger"].get_logger("shotgen.migration.wavelet")
    return logging.getLogger("shotgen.migration.wavelet")


def min_ppw_for_space_order(space_order: int) -> float:
    """Return conservative minimum points per wavelength for a given FD spatial order."""
    if space_order <= 2:
        return 10.0
    if space_order in _MIN_PPW_BY_SPACE_ORDER:
        return _MIN_PPW_BY_SPACE_ORDER[space_order]
    return 4.0


def max_cfl_for_space_order(space_order: int) -> float:
    """Return conservative 2D acoustic Courant limit for a given FD spatial order."""
    if space_order <= 2:
        return 1.0
    if space_order in _MAX_CFL_BY_SPACE_ORDER:
        return _MAX_CFL_BY_SPACE_ORDER[space_order]
    return 0.778


def build_bandpass_taper(
    freqs: np.ndarray,
    f_max: float | None = None,
    f_min: float = 0.0,
    taper_fraction: float = 0.2,
    zero_dc: bool = True,
) -> np.ndarray:
    """
    Construct a zero-phase cosine/Tukey bandpass taper B(omega) in [0, 1].

    Parameters
    ----------
    freqs : np.ndarray
        Non-negative frequency axis in Hz (e.g. from ``np.fft.rfftfreq``).
    f_max : float, optional
        Upper cutoff frequency in Hz where B(f) reaches 0. If None, no high-cut is applied.
    f_min : float, optional
        Lower cutoff frequency in Hz where B(f) starts rising from 0 (default: 0.0).
    taper_fraction : float, optional
        Fraction of the cutoff frequency used for the raised-cosine roll-off
        (default: 0.2, i.e. cosine roll-off from 0.8*f_max to f_max).
    zero_dc : bool, optional
        If True (default), force B(0 Hz) = 0 so finite-window truncation DC residuals
        in the reference wavelet are never amplified into a DC pedestal.

    Returns
    -------
    np.ndarray
        Real-valued zero-phase taper array matching ``freqs.shape``.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    if taper_fraction < 0.0 or taper_fraction > 1.0:
        raise ValueError(f"taper_fraction must be in [0, 1], got {taper_fraction}.")
    if f_min < 0.0:
        raise ValueError(f"f_min must be non-negative, got {f_min}.")
    if f_max is not None and f_max <= f_min:
        raise ValueError(f"f_max ({f_max} Hz) must be strictly greater than f_min ({f_min} Hz).")

    taper = np.ones_like(freqs, dtype=np.float64)

    if zero_dc:
        taper[freqs == 0.0] = 0.0

    if f_min > 0.0:
        taper[freqs <= f_min] = 0.0
        if taper_fraction > 0.0:
            if f_max is not None:
                bw = f_max - f_min
                f_low_end = min(f_min + max(f_min * taper_fraction, 0.5 * taper_fraction * bw), 0.5 * (f_min + f_max))
            else:
                f_low_end = f_min * (1.0 + taper_fraction)
            if f_low_end > f_min:
                low_mask = (freqs > f_min) & (freqs < f_low_end)
                taper[low_mask] *= 0.5 * (
                    1.0 - np.cos(np.pi * (freqs[low_mask] - f_min) / (f_low_end - f_min))
                )

    if f_max is not None:
        taper[freqs >= f_max] = 0.0
        if taper_fraction > 0.0:
            f_high_start = f_max * (1.0 - taper_fraction)
            if f_min > 0.0:
                f_high_start = max(f_high_start, 0.5 * (f_min + f_max))
            if f_max > f_high_start:
                high_mask = (freqs > f_high_start) & (freqs < f_max)
                taper[high_mask] *= 0.5 * (
                    1.0 + np.cos(np.pi * (freqs[high_mask] - f_high_start) / (f_max - f_high_start))
                )

    return taper


def compute_inverse_wavelet(
    ref_wavelet: np.ndarray,
    dt: float,
    epsilon: float = 1e-2,
    f_max: float | None = None,
    f_min: float = 0.0,
    taper_fraction: float = 0.2,
    t0: float | None = None,
    normalize_energy: bool = True,
) -> np.ndarray:
    """
    Construct a water-level (Tikhonov) stabilized inverse (whitening) wavelet
    for zero-lag cross-correlation RTM.

    In the frequency domain, the water-level inverse filter is:
        W_inv(w) = [ W*(w) / (|W(w)|^2 + eps * max(|W|^2)) ] * B(w)

    Because zero-lag cross-correlation between the receiver wavefield (carrying W(w))
    and the forward source wavefield (carrying S(w)) has spectrum W(w) * S*(w),
    setting S(w) = W_inv*(w) (equivalently time-reversing the convolution inverse
    around t=0, which for a symmetric delayed Ricker aligns its peak back to +t0)
    yields a zero-phase, zero-lag spiking deconvolution spectrum for both symmetric
    and asymmetric wavelets:
        W(w) * S*(w) = [ |W(w)|^2 / (|W(w)|^2 + eps * max(|W|^2)) ] * B(w)

    Parameters
    ----------
    ref_wavelet : np.ndarray
        1D reference shot wavelet w(t) of length ``nt``.
    dt : float
        Time sampling interval in seconds (s).
    epsilon : float, optional
        Dimensionless Tikhonov water-level stabilization parameter (default: 1e-2).
    f_max : float, optional
        Upper frequency limit in Hz for the zero-phase cosine bandpass taper B(w).
        If None, no upper taper is applied (up to Nyquist).
    f_min : float, optional
        Lower frequency limit in Hz for B(w) (default: 0.0).
    taper_fraction : float, optional
        Cosine roll-off fraction at bandpass edges (default: 0.2).
    t0 : float, optional
        Optional target peak alignment time in seconds. When None (default),
        the inverse wavelet automatically preserves the exact sub-sample peak
        delay of ``ref_wavelet`` via conjugate symmetry of S(w) = W_inv*(w).
        If provided, a relative linear phase shift ``t0 - t_peak_w`` aligns the
        main lobe to ``t0`` (note: setting ``t0 != t_peak_w`` shifts the
        cross-correlation peak to lag ``t_peak_w - t0``).
    normalize_energy : bool, optional
        If True (default), scale the output wavelet to match the L2 energy of
        ``ref_wavelet`` so shot amplitudes remain comparable across shots/modes.

    Returns
    -------
    np.ndarray
        1D stabilized inverse wavelet of length ``nt`` and same floating dtype
        as ``ref_wavelet`` (or float64 if integer input).
    """
    w = np.asarray(ref_wavelet, dtype=np.float64).reshape(-1)
    nt = w.shape[0]
    if nt < 2:
        raise ValueError(f"ref_wavelet must have at least 2 samples, got {nt}.")
    if dt <= 0.0:
        raise ValueError(f"dt must be strictly positive (in seconds), got {dt}.")
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be strictly positive, got {epsilon}.")

    ref_norm = float(np.linalg.norm(w))
    if ref_norm == 0.0:
        raise ValueError("ref_wavelet is identically zero; cannot compute inverse wavelet.")

    # Zero-pad to >= 2 * nt to prevent circular wrap-around of the pre-t0 tail into t ~ tn
    nfft = 1 << int(np.ceil(np.log2(max(2 * nt, 256))))
    freqs = np.fft.rfftfreq(nfft, d=dt)

    W = np.fft.rfft(w, n=nfft)
    W_power = np.abs(W) ** 2
    max_power = float(np.max(W_power))
    if max_power <= 0.0:
        raise ValueError("Reference wavelet spectrum has zero peak power.")

    B = build_bandpass_taper(
        freqs, f_max=f_max, f_min=f_min, taper_fraction=taper_fraction, zero_dc=True
    )

    # Stabilized inverse in frequency domain: W_inv(w) = W*(w) / (|W|^2 + eps*max(|W|^2)) * B(w)
    W_inv = (np.conj(W) / (W_power + epsilon * max_power)) * B

    # Cross-correlation spectrum is W(w) * S*(w); setting S(w) = W_inv*(w)
    # cancels wavelet phase for arbitrary (symmetric or causal) wavelets.
    S = np.conj(W_inv)
    if t0 is not None:
        t_peak_w = float(np.argmax(np.abs(w))) * dt
        S = S * np.exp(-2j * np.pi * freqs * (float(t0) - t_peak_w))

    w_inv_full = np.fft.irfft(S, n=nfft)
    w_inv = w_inv_full[:nt].copy()

    # Smooth causal fade-in at t=0 if truncation left a non-negligible step discontinuity
    peak_idx = int(np.argmax(np.abs(w_inv)))
    peak_abs = float(np.max(np.abs(w_inv)))
    if peak_abs > 0.0 and peak_idx >= 4 and abs(w_inv[0]) > 1e-3 * peak_abs:
        fade_len = min(max(4, peak_idx // 3), peak_idx)
        fade = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len, dtype=np.float64) / fade_len))
        w_inv[:fade_len] *= fade

    if normalize_energy:
        inv_norm = float(np.linalg.norm(w_inv))
        if inv_norm > 0.0:
            w_inv *= ref_norm / inv_norm

    out_dtype = (
        ref_wavelet.dtype
        if np.issubdtype(np.asarray(ref_wavelet).dtype, np.floating)
        else np.float64
    )
    return w_inv.astype(out_dtype, copy=False)


def build_source_wavelet(
    ref_wavelet: np.ndarray,
    dt: float,
    mode: str = "ricker",
    epsilon: float = 1e-2,
    f_max: float | None = None,
    f_min: float | None = None,
    taper_fraction: float = 0.2,
    f0: float | None = None,
    t0: float | None = None,
    normalize_energy: bool = True,
) -> tuple[np.ndarray, float | None]:
    """
    Build the forward-propagation source wavelet for the requested mode.

    Parameters
    ----------
    ref_wavelet : np.ndarray
        Reference Ricker wavelet from the acquisition geometry.
    dt : float
        Simulation time step in seconds (s).
    mode : {"ricker", "impulse", "inverse"}
        Source wavelet mode (default: "ricker").
    epsilon : float
        Tikhonov water-level parameter for ``mode="inverse"``.
    f_max : float, optional
        Upper frequency cutoff (Hz) for ``mode="inverse"``. If None, defaults to
        ``min(2.5 * f0, 0.9 * f_nyquist)`` when ``f0`` is provided.
    f_min : float
        Lower frequency cutoff (Hz) for ``mode="inverse"``.
    taper_fraction : float
        Cosine taper fraction for ``mode="inverse"``.
    f0 : float, optional
        Dominant frequency of the reference Ricker wavelet in Hz.
    t0 : float, optional
        Optional explicit peak alignment time in seconds.
    normalize_energy : bool
        Match L2 energy to ``ref_wavelet``.

    Returns
    -------
    tuple[np.ndarray, float | None]
        ``(source_wavelet, requested_or_default_f_max_hz)``.
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm not in VALID_WAVELET_MODES:
        raise ValueError(
            f"Invalid source_wavelet_mode '{mode}'. Expected one of {VALID_WAVELET_MODES}."
        )
    if dt <= 0.0:
        raise ValueError(f"dt must be strictly positive (in seconds), got {dt}.")

    ref_arr = np.asarray(ref_wavelet)
    if ref_arr.size == 0:
        raise ValueError("ref_wavelet must be non-empty.")

    f_nyq = 0.5 / float(dt)

    if mode_norm == "ricker":
        eff_fmax = float(2.5 * f0) if f0 is not None else None
        return ref_arr.copy(), eff_fmax

    if mode_norm == "impulse":
        ref_flat = ref_arr.reshape(-1)
        nt = ref_flat.size
        out_dtype = ref_arr.dtype if np.issubdtype(ref_arr.dtype, np.floating) else np.float64
        imp = np.zeros(nt, dtype=np.float64)
        global_peak_idx = int(np.argmax(np.abs(ref_flat)))
        if t0 is not None:
            peak_idx = int(np.clip(np.round(float(t0) / dt), 0, nt - 1))
        else:
            peak_idx = global_peak_idx
        sign = 1.0 if ref_flat[global_peak_idx] >= 0.0 else -1.0
        imp[peak_idx] = sign
        if normalize_energy:
            ref_norm = float(np.linalg.norm(ref_flat.astype(np.float64)))
            if ref_norm > 0.0:
                imp *= ref_norm
        return imp.astype(out_dtype, copy=False), f_nyq

    # mode_norm == "inverse"
    eff_fmax = f_max
    if eff_fmax is None and f0 is not None:
        eff_fmax = min(2.5 * float(f0), 0.9 * f_nyq)

    applied_fmax = min(eff_fmax, f_nyq) if eff_fmax is not None else None
    if f_min is None:
        if f0 is not None:
            eff_fmin = 0.25 * float(f0)
            if applied_fmax is not None:
                eff_fmin = min(eff_fmin, 0.45 * applied_fmax)
        else:
            eff_fmin = 0.0
    else:
        eff_fmin = float(f_min)

    w_inv = compute_inverse_wavelet(
        ref_wavelet=ref_arr,
        dt=dt,
        epsilon=epsilon,
        f_max=applied_fmax,
        f_min=eff_fmin,
        taper_fraction=taper_fraction,
        t0=t0,
        normalize_energy=normalize_energy,
    )
    return w_inv, eff_fmax


def validate_dispersion_and_cfl(
    f_max: float | None,
    v_min: float,
    v_max: float,
    spacing: tuple[float, float],
    dt: float,
    space_order: int = 8,
    critical_dt: float | None = None,
    mode: str = "inverse",
    logger=None,
) -> dict[str, Any]:
    """
    Validate ``f_max`` against the finite-difference grid dispersion limit
    (points per wavelength) and CFL stability condition.

    All physical inputs use SI units:
    - ``f_max`` in Hz
    - ``v_min``, ``v_max`` in m/s
    - ``spacing`` ``(dx, dz)`` in meters
    - ``dt``, ``critical_dt`` in seconds

    Emits warnings (both ``warnings.warn`` and ``logger.warning``) whenever
    boosting high frequencies risks numerical dispersion or CFL instability.
    """
    dx, dz = float(spacing[0]), float(spacing[1])
    if dx <= 0.0 or dz <= 0.0:
        raise ValueError(f"spacing (dx, dz) must be strictly positive, got ({dx}, {dz}).")
    if dt <= 0.0:
        raise ValueError(f"dt must be strictly positive (in seconds), got {dt}.")
    if v_min <= 0.0 or v_max <= 0.0:
        raise ValueError(f"v_min and v_max must be strictly positive, got ({v_min}, {v_max}).")

    log = logger if logger is not None else _get_logger()
    h_max = max(dx, dz)
    f_nyq = 0.5 / float(dt)
    req_ppw = min_ppw_for_space_order(int(space_order))
    max_cfl = max_cfl_for_space_order(int(space_order))
    f_disp = float(v_min) / (req_ppw * h_max)

    # 2D acoustic Courant number: v_max * dt * sqrt(1/dx^2 + 1/dz^2)
    cfl_number = float(v_max) * float(dt) * float(np.sqrt(1.0 / dx**2 + 1.0 / dz**2))

    requested_fmax = f_nyq if f_max is None else float(f_max)
    applied_fmax = min(requested_fmax, f_nyq)
    ppw = float(v_min) / (applied_fmax * h_max) if applied_fmax > 0.0 else float("inf")

    dispersion_ok = ppw >= req_ppw
    nyquist_ok = requested_fmax <= f_nyq
    cfl_ok = (
        (dt <= float(critical_dt) * (1.0 + 1e-6))
        if critical_dt is not None
        else (cfl_number <= max_cfl)
    )

    warning_messages: list[str] = []

    if not nyquist_ok:
        msg = (
            f"[RTM wavelet='{mode}'] Requested f_max={requested_fmax:.2f} Hz exceeds Nyquist "
            f"frequency ({f_nyq:.2f} Hz for dt={dt * 1e3:.3f} ms). High frequencies will be clipped."
        )
        warning_messages.append(msg)

    if not dispersion_ok:
        if str(mode).strip().lower() == "impulse":
            remedy = (
                f"A discrete impulse injects broadband energy up to Nyquist; consider using "
                f"source_wavelet_mode='inverse' with wavelet_f_max <= {f_disp:.1f} Hz or increasing space_order."
            )
        else:
            remedy = (
                f"Consider lowering wavelet_f_max <= {f_disp:.1f} Hz or increasing space_order."
            )
        msg = (
            f"[RTM wavelet='{mode}'] High-frequency numerical dispersion risk: "
            f"f_max={applied_fmax:.2f} Hz yields {ppw:.2f} PPW (v_min={v_min:.1f} m/s, "
            f"max(dx,dz)={h_max:.2f} m), below the recommended {req_ppw:.1f} PPW for "
            f"space_order={space_order} (dispersion-safe limit f_disp={f_disp:.2f} Hz). "
            f"{remedy}"
        )
        warning_messages.append(msg)

    if not cfl_ok:
        if critical_dt is not None:
            msg = (
                f"[RTM wavelet='{mode}'] CFL stability risk: dt={dt * 1e3:.4f} ms exceeds "
                f"model critical_dt={critical_dt * 1e3:.4f} ms (CFL={cfl_number:.3f})."
            )
        else:
            msg = (
                f"[RTM wavelet='{mode}'] CFL stability risk: 2D Courant number "
                f"CFL={cfl_number:.3f} > {max_cfl:.3f} for space_order={space_order} "
                f"(v_max={v_max:.1f} m/s, dt={dt * 1e3:.4f} ms)."
            )
        warning_messages.append(msg)

    for msg in warning_messages:
        log.warning(msg)
        warnings.warn(msg, category=UserWarning, stacklevel=2)

    return {
        "requested_f_max_hz": requested_fmax,
        "f_max_hz": applied_fmax,
        "f_nyquist_hz": f_nyq,
        "f_dispersion_hz": f_disp,
        "ppw": ppw,
        "required_ppw": req_ppw,
        "cfl_number": cfl_number,
        "max_cfl": max_cfl,
        "dispersion_ok": dispersion_ok,
        "nyquist_ok": nyquist_ok,
        "cfl_ok": cfl_ok,
        "warnings": warning_messages,
    }


def analyze_wavelet_crosscorr(
    ref_wavelet: np.ndarray,
    source_wavelet: np.ndarray,
    dt: float,
    f0: float | None = None,
    f_max: float | None = None,
) -> dict[str, Any]:
    """
    Compute 1D cross-correlation diagnostics between ``ref_wavelet`` and ``source_wavelet``:
    peak lag, main-lobe FWHM (ms), sidelobe-to-main-lobe ratio, and passband spectral flatness.
    """
    w = np.asarray(ref_wavelet, dtype=np.float64).reshape(-1)
    s = np.asarray(source_wavelet, dtype=np.float64).reshape(-1)
    if w.shape != s.shape:
        raise ValueError(f"Wavelet shapes must match, got {w.shape} and {s.shape}.")
    nt = w.shape[0]

    cc = np.correlate(w, s, mode="full")
    lags = (np.arange(2 * nt - 1) - (nt - 1)) * float(dt)

    peak_idx = int(np.argmax(np.abs(cc)))
    peak_val = float(cc[peak_idx])
    peak_abs = abs(peak_val)
    peak_lag_s = float(lags[peak_idx])
    cc_norm = cc / peak_val if peak_abs > 0.0 else np.zeros_like(cc)

    # Interpolated Full-Width at Half-Maximum (FWHM) around main lobe peak
    left = peak_idx
    while left > 0 and cc_norm[left] >= 0.5:
        left -= 1
    if left < peak_idx and cc_norm[left] < 0.5:
        frac_l = (0.5 - cc_norm[left]) / (cc_norm[left + 1] - cc_norm[left] + 1e-30)
        t_left = lags[left] + frac_l * dt
    else:
        t_left = lags[left]

    right = peak_idx
    while right < len(cc_norm) - 1 and cc_norm[right] >= 0.5:
        right += 1
    if right > peak_idx and cc_norm[right] < 0.5:
        frac_r = (cc_norm[right - 1] - 0.5) / (cc_norm[right - 1] - cc_norm[right] + 1e-30)
        t_right = lags[right - 1] + frac_r * dt
    else:
        t_right = lags[right]

    fwhm_ms = float((t_right - t_left) * 1e3)

    # Sidelobe ratio: max |cc_norm| outside the main lobe (beyond first zero crossings)
    zl = peak_idx
    while zl > 0 and cc_norm[zl] > 0.0:
        zl -= 1
    zr = peak_idx
    while zr < len(cc_norm) - 1 and cc_norm[zr] > 0.0:
        zr += 1

    left_side = float(np.max(np.abs(cc_norm[: zl + 1]))) if zl >= 0 else 0.0
    right_side = float(np.max(np.abs(cc_norm[zr:]))) if zr < len(cc_norm) else 0.0
    sidelobe_ratio = max(left_side, right_side)

    # Spectral flatness (Wiener entropy: geometric mean / arithmetic mean of amplitude spectrum)
    nfft = 1 << int(np.ceil(np.log2(max(2 * len(cc), 512))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    spec = np.abs(np.fft.rfft(cc, n=nfft))

    f_lo = 0.45 * float(f0) if f0 is not None else 0.05 * (0.5 / dt)
    f_hi = 0.8 * float(f_max) if f_max is not None else (2.0 * float(f0) if f0 is not None else 0.4 * (0.5 / dt))
    if f_hi <= f_lo:
        f_hi = min(0.5 / dt, f_lo * 2.0)

    pb = (freqs >= f_lo) & (freqs <= f_hi)
    if np.any(pb):
        sp = spec[pb] + 1e-30
        spectral_flatness = float(np.exp(np.mean(np.log(sp))) / np.mean(sp))
    else:
        spectral_flatness = 0.0

    return {
        "lags_s": lags,
        "crosscorr": cc,
        "crosscorr_norm": cc_norm,
        "peak_lag_ms": peak_lag_s * 1e3,
        "peak_value": peak_val,
        "fwhm_ms": fwhm_ms,
        "sidelobe_ratio": sidelobe_ratio,
        "spectral_flatness": spectral_flatness,
        "freqs_hz": freqs,
        "spectrum": spec,
    }
