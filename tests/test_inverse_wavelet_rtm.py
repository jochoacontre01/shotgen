import json
import sys
import warnings

import numpy as np
import pytest
from shotgen_gpu.engine.rtm import ReverseTimeMigration
from shotgen_gpu.engine.wavelet import (
    analyze_wavelet_crosscorr,
    build_bandpass_taper,
    build_source_wavelet,
    compute_inverse_wavelet,
    validate_dispersion_and_cfl,
)


def _make_ricker(nt=500, dt=0.002, f0=20.0, t0=None):
    t0 = (1.0 / f0) if t0 is None else t0
    t = np.arange(nt, dtype=np.float64) * dt
    r = np.pi * f0 * (t - t0)
    return (1.0 - 2.0 * r**2) * np.exp(-r**2)


def _make_asymmetric_berlage(nt=500, dt=0.002, f0=20.0, t_onset=0.08):
    t = np.arange(nt, dtype=np.float64) * dt
    tau = np.maximum(t - t_onset, 0.0)
    w = (tau**2) * np.exp(-35.0 * tau) * np.cos(2.0 * np.pi * f0 * tau)
    w[t < t_onset] = 0.0
    return w / np.max(np.abs(w))


def test_bandpass_taper_properties_and_validation():
    freqs = np.linspace(0.0, 250.0, 501)
    taper = build_bandpass_taper(freqs, f_max=100.0, f_min=10.0, taper_fraction=0.2)

    assert taper.shape == freqs.shape
    assert np.all(taper >= 0.0) and np.all(taper <= 1.0)
    assert taper[0] == 0.0
    assert np.all(taper[freqs <= 10.0] == 0.0)
    assert np.all(taper[freqs >= 100.0] == 0.0)
    assert np.allclose(taper[(freqs >= 20.0) & (freqs <= 75.0)], 1.0)

    # Even with f_min=0, DC is zeroed by default
    taper_dc = build_bandpass_taper(freqs, f_max=100.0, f_min=0.0, taper_fraction=0.2)
    assert taper_dc[0] == 0.0

    with pytest.raises(ValueError, match="taper_fraction"):
        build_bandpass_taper(freqs, f_max=100.0, taper_fraction=1.5)
    with pytest.raises(ValueError, match="f_min"):
        build_bandpass_taper(freqs, f_max=100.0, f_min=-5.0)
    with pytest.raises(ValueError, match="strictly greater"):
        build_bandpass_taper(freqs, f_max=10.0, f_min=20.0)


def test_1d_crosscorr_comparison_ricker_impulse_inverse():
    """Compare 1D cross-correlation metrics across ricker, impulse, and inverse modes."""
    dt = 0.001
    nt = 600
    f0 = 20.0
    f_max = 60.0
    ref = _make_ricker(nt=nt, dt=dt, f0=f0)

    w_ricker, _ = build_source_wavelet(ref, dt=dt, mode="ricker", f0=f0)
    w_impulse, _ = build_source_wavelet(ref, dt=dt, mode="impulse", f0=f0)
    w_inverse, _ = build_source_wavelet(
        ref, dt=dt, mode="inverse", epsilon=1e-2, f_max=f_max, f0=f0
    )

    # Energy normalization: all three modes match reference L2 energy
    ref_energy = np.linalg.norm(ref)
    assert np.isclose(np.linalg.norm(w_ricker), ref_energy, rtol=1e-6)
    assert np.isclose(np.linalg.norm(w_impulse), ref_energy, rtol=1e-6)
    assert np.isclose(np.linalg.norm(w_inverse), ref_energy, rtol=1e-6)

    # Zero-padding prevents circular wrap-around at trace end, and start has no hard step
    tail_ratio = np.linalg.norm(w_inverse[-30:]) / np.linalg.norm(w_inverse)
    assert tail_ratio < 1e-3
    assert abs(w_inverse[0]) < 1e-3 * np.max(np.abs(w_inverse))

    m_ricker = analyze_wavelet_crosscorr(ref, w_ricker, dt=dt, f0=f0, f_max=f_max)
    m_impulse = analyze_wavelet_crosscorr(ref, w_impulse, dt=dt, f0=f0, f_max=f_max)
    m_inverse = analyze_wavelet_crosscorr(ref, w_inverse, dt=dt, f0=f0, f_max=f_max)

    # All three must align to zero lag
    assert abs(m_ricker["peak_lag_ms"]) <= dt * 1e3
    assert abs(m_impulse["peak_lag_ms"]) <= dt * 1e3
    assert abs(m_inverse["peak_lag_ms"]) <= dt * 1e3

    # Inverse wavelet must flatten spectrum and reduce sidelobes & main-lobe width vs Ricker autocorrelation
    assert m_inverse["spectral_flatness"] > m_impulse["spectral_flatness"] > m_ricker["spectral_flatness"]
    assert m_inverse["spectral_flatness"] > 0.85
    assert m_inverse["sidelobe_ratio"] < m_ricker["sidelobe_ratio"]
    assert m_inverse["fwhm_ms"] < m_ricker["fwhm_ms"]


def test_asymmetric_wavelet_zero_phase_and_t0_shift():
    """Verify compute_inverse_wavelet cancels phase for asymmetric wavelets both with t0=None and explicit t0."""
    dt = 0.002
    nt = 500
    f0 = 20.0
    ref = _make_asymmetric_berlage(nt=nt, dt=dt, f0=f0, t_onset=0.08)
    t_peak = float(np.argmax(np.abs(ref))) * dt

    w_inv_auto = compute_inverse_wavelet(ref, dt=dt, epsilon=1e-2, f_max=60.0)
    w_inv_t0 = compute_inverse_wavelet(ref, dt=dt, epsilon=1e-2, f_max=60.0, t0=t_peak)

    # Must produce identical zero-lag cross-correlation when t0 == t_peak
    assert np.allclose(w_inv_auto, w_inv_t0, rtol=1e-6, atol=1e-6)
    m_auto = analyze_wavelet_crosscorr(ref, w_inv_auto, dt=dt, f0=f0, f_max=60.0)
    m_t0 = analyze_wavelet_crosscorr(ref, w_inv_t0, dt=dt, f0=f0, f_max=60.0)
    assert abs(m_auto["peak_lag_ms"]) <= dt * 1e3
    assert abs(m_t0["peak_lag_ms"]) <= dt * 1e3
    assert m_t0["peak_value"] > 0.0


def test_impulse_explicit_t0_preserves_global_polarity():
    """Verify impulse mode with explicit t0 on a negative sidelobe does not flip polarity."""
    dt = 0.001
    nt = 300
    f0 = 20.0
    ref = _make_ricker(nt=nt, dt=dt, f0=f0)  # global peak is +1.0 at 50 ms
    # Pick a time inside the negative sidelobe of the Ricker wavelet (~30 ms)
    neg_idx = int(np.argmin(ref))
    t_neg = neg_idx * dt
    assert ref[neg_idx] < 0.0

    imp, _ = build_source_wavelet(ref, dt=dt, mode="impulse", t0=t_neg)
    assert imp[neg_idx] > 0.0
    assert np.isclose(np.linalg.norm(imp), np.linalg.norm(ref), rtol=1e-6)


def test_inverse_wavelet_input_validation_and_edge_cases():
    ref = _make_ricker(nt=128, dt=0.002, f0=20.0)
    with pytest.raises(ValueError, match="epsilon"):
        compute_inverse_wavelet(ref, dt=0.002, epsilon=0.0)
    with pytest.raises(ValueError, match="dt"):
        compute_inverse_wavelet(ref, dt=-0.001)
    with pytest.raises(ValueError, match="identically zero"):
        compute_inverse_wavelet(np.zeros(64), dt=0.002)
    with pytest.raises(ValueError, match="Invalid source_wavelet_mode"):
        build_source_wavelet(ref, dt=0.002, mode="bogus")
    with pytest.raises(ValueError, match="dt"):
        build_source_wavelet(ref, dt=0.0, mode="ricker")
    with pytest.raises(ValueError, match="non-empty"):
        build_source_wavelet(np.array([]), dt=0.002, mode="impulse")

    # Edge case: f0=None and f_max=None in inverse mode still works cleanly
    w_inv, eff_fmax = build_source_wavelet(ref, dt=0.002, mode="inverse", f0=None, f_max=None)
    assert w_inv.shape == ref.shape
    assert np.all(np.isfinite(w_inv))
    assert eff_fmax is None


def test_dispersion_and_cfl_validation_warnings():
    # Safe configuration: v_min=2000 m/s, dx=10 m, space_order=4 (req PPW=5 -> f_disp=40 Hz)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_safe = validate_dispersion_and_cfl(
            f_max=35.0,
            v_min=2000.0,
            v_max=3000.0,
            spacing=(10.0, 10.0),
            dt=0.001,
            space_order=4,
            critical_dt=0.002,
            mode="inverse",
        )
    assert rep_safe["dispersion_ok"]
    assert rep_safe["nyquist_ok"]
    assert rep_safe["cfl_ok"]
    assert len(caught) == 0

    # Dispersive configuration: f_max=80 Hz -> PPW=2.5 < 5.0
    with pytest.warns(UserWarning, match="High-frequency numerical dispersion risk"):
        rep_disp = validate_dispersion_and_cfl(
            f_max=80.0,
            v_min=2000.0,
            v_max=3000.0,
            spacing=(10.0, 10.0),
            dt=0.001,
            space_order=4,
            critical_dt=0.002,
            mode="inverse",
        )
    assert not rep_disp["dispersion_ok"]
    assert rep_disp["ppw"] == pytest.approx(2.5)

    # Nyquist exceeded: f_max=600 Hz > f_nyq=500 Hz; ppw computed from clamped f_nyq
    with pytest.warns(UserWarning, match="exceeds Nyquist"):
        rep_nyq = validate_dispersion_and_cfl(
            f_max=600.0,
            v_min=2000.0,
            v_max=3000.0,
            spacing=(10.0, 10.0),
            dt=0.001,
            space_order=4,
            critical_dt=0.002,
            mode="inverse",
        )
    assert not rep_nyq["nyquist_ok"]
    assert rep_nyq["f_max_hz"] == pytest.approx(500.0)

    # CFL violation with critical_dt=None for space_order=4 (max_cfl=0.866)
    with pytest.warns(UserWarning, match="CFL stability risk"):
        rep_cfl = validate_dispersion_and_cfl(
            f_max=30.0,
            v_min=2000.0,
            v_max=3000.0,
            spacing=(10.0, 10.0),
            dt=0.0022,  # CFL = 3000 * 0.0022 * sqrt(2)/10 = 0.933 > 0.866
            space_order=4,
            critical_dt=None,
            mode="inverse",
        )
    assert not rep_cfl["cfl_ok"]

    # Non-positive inputs rejected
    with pytest.raises(ValueError, match="spacing"):
        validate_dispersion_and_cfl(30.0, 2000.0, 3000.0, (0.0, 10.0), 0.001)


def test_rtm_synthetic_three_modes_device_agnostic():
    """
    Run a small synthetic 2-layer RTM test comparing 'ricker', 'impulse', and 'inverse'
    modes using device='auto' (adapts cleanly to GPU or CPU-only machines).
    Reflector at z=140 m (2-way + Ricker peak delay ~190 ms) arrives cleanly within tn=320 ms.
    """
    nbl = 10
    nx, nz = 40, 32
    vp = 2000.0 * np.ones((nx, nz), dtype=np.float32)
    vp[:, 14:] = 2800.0

    common_kwargs = {
        "vp": vp,
        "n_sources": 1,
        "n_receivers": 9,
        "origin": (0.0, 0.0),
        "spacing": (10.0, 10.0),
        "nbl": nbl,
        "t0": 0.0,
        "tn": 320.0,
        "f0": 20.0,
        "smooth_sigma": 3.0,
        "space_order": 4,
        "device": "auto",
    }

    rtm_default = ReverseTimeMigration(**common_kwargs)
    img_default = rtm_default.run(save_wavefield=False)

    rtm_ricker = ReverseTimeMigration(**common_kwargs, source_wavelet_mode="ricker")
    img_ricker = rtm_ricker.run(save_wavefield=False)

    # Default mode must match explicit 'ricker' bit-for-bit
    assert np.array_equal(img_default, img_ricker)

    rtm_impulse = ReverseTimeMigration(**common_kwargs, source_wavelet_mode="impulse")
    img_impulse = rtm_impulse.run(save_wavefield=False)

    rtm_inverse = ReverseTimeMigration(
        **common_kwargs,
        source_wavelet_mode="inverse",
        wavelet_epsilon=1e-2,
        wavelet_f_max=40.0,
    )
    img_inverse = rtm_inverse.run(save_wavefield=False)
    # Repeated run on the same instance must remain deterministic
    img_inverse_repeat = rtm_inverse.run(save_wavefield=False)
    assert np.allclose(img_inverse, img_inverse_repeat, rtol=1e-6, atol=1e-6)

    # Shot residuals must remain identical across all three modes (Ricker data untouched)
    assert np.allclose(rtm_ricker.shots, rtm_impulse.shots, rtol=1e-5, atol=1e-6)
    assert np.allclose(rtm_ricker.shots, rtm_inverse.shots, rtol=1e-5, atol=1e-6)

    # All images valid, finite, non-zero, and distinct across modes
    for name, img in [("ricker", img_ricker), ("impulse", img_impulse), ("inverse", img_inverse)]:
        cropped = img[nbl:-nbl, nbl:-nbl]
        assert cropped.shape == vp.shape, f"{name} shape mismatch"
        assert np.all(np.isfinite(cropped)), f"{name} contains non-finite values"
        assert np.max(np.abs(cropped)) > 1e-12, f"{name} image is empty"

    assert not np.allclose(img_ricker, img_inverse)
    assert not np.allclose(img_ricker, img_impulse)


def test_rtm_from_data_inverse_wavelet_default_fmax():
    """Verify from_data=True RTM executes cleanly with source_wavelet_mode='inverse' and default f_max."""
    nbl = 8
    nx, nz = 32, 30
    vp = 2000.0 * np.ones((nx, nz), dtype=np.float32)
    vp[:, 13:] = 2600.0

    # Generate synthetic Ricker shot record first using default mode
    rtm_gen = ReverseTimeMigration(
        vp=vp,
        n_sources=1,
        n_receivers=7,
        origin=(0.0, 0.0),
        spacing=(10.0, 10.0),
        nbl=nbl,
        t0=0.0,
        tn=280.0,
        f0=20.0,
        smooth_sigma=3.0,
        space_order=4,
        device="auto",
    )
    rtm_gen.run(save_wavefield=False)

    shots_data = np.transpose(rtm_gen.shots, (0, 2, 1))
    time_s = np.linspace(0.0, 0.280, shots_data.shape[-1])

    rtm_inv = ReverseTimeMigration(
        vp=vp,
        sources=rtm_gen.sources,
        receivers=rtm_gen.receivers,
        shots=shots_data,
        time=time_s,
        origin=(0.0, 0.0),
        spacing=(10.0, 10.0),
        nbl=nbl,
        f0=20.0,
        smooth_sigma=3.0,
        space_order=4,
        device="auto",
        source_wavelet_mode="inverse",
        wavelet_epsilon=1e-2,
    )
    assert rtm_inv.effective_wavelet_f_max is not None
    img = rtm_inv.run(save_wavefield=False, preview=False)
    cropped = img[nbl:-nbl, nbl:-nbl]
    assert cropped.shape == vp.shape
    assert np.all(np.isfinite(cropped))
    assert np.max(np.abs(cropped)) > 1e-12


def test_rtm_invalid_wavelet_params_raise():
    vp = 1500.0 * np.ones((20, 20), dtype=np.float32)
    base = {
        "vp": vp,
        "n_sources": 1,
        "n_receivers": 2,
        "origin": (0.0, 0.0),
        "spacing": (10.0, 10.0),
        "nbl": 5,
        "t0": 0.0,
        "tn": 100.0,
        "f0": 20.0,
        "space_order": 2,
        "device": "auto",
    }
    with pytest.raises(ValueError, match="Invalid source_wavelet_mode"):
        ReverseTimeMigration(**base, source_wavelet_mode="invalid_mode")
    with pytest.raises(ValueError, match="wavelet_epsilon"):
        ReverseTimeMigration(**base, source_wavelet_mode="ricker", wavelet_epsilon=-1e-2)
    with pytest.raises(ValueError, match="wavelet_f_max"):
        ReverseTimeMigration(**base, source_wavelet_mode="ricker", wavelet_f_max=-5.0)
    with pytest.raises(ValueError, match="wavelet_taper_fraction"):
        ReverseTimeMigration(**base, source_wavelet_mode="ricker", wavelet_taper_fraction=1.5)


def test_rtm_cli_wavelet_flags_and_null_config(monkeypatch, tmp_path):
    """Test CLI flags --source-wavelet-mode, --wavelet-epsilon, --wavelet-f-max, and JSON null handling."""
    from shotgen_gpu.cli import main

    cfg = {
        "task": "rtm",
        "dataset_dir": str(tmp_path),
        "source_wavelet_mode": "impulse",
        "wavelet_epsilon": 0.05,
        "wavelet_f_max": 45.0,
        "output_dir": str(tmp_path / "out"),
    }
    cfg_file = tmp_path / "rtm_wavelet_config.json"
    with open(cfg_file, "w") as f:
        json.dump(cfg, f)

    captured_kwargs = {}

    class MockRTM:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

        def run(self, **kwargs):
            return np.zeros((10, 10))

    monkeypatch.setattr("shotgen_gpu.cli.ReverseTimeMigration", MockRTM)

    # 1. CLI flags override config
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "shotgen-gpu",
            "-c",
            str(cfg_file),
            "--source-wavelet-mode",
            "inverse",
            "--wavelet-epsilon",
            "0.02",
            "--wavelet-f-max",
            "55.0",
        ],
    )
    main()
    assert captured_kwargs["source_wavelet_mode"] == "inverse"
    assert captured_kwargs["wavelet_epsilon"] == pytest.approx(0.02)
    assert captured_kwargs["wavelet_f_max"] == pytest.approx(55.0)

    # 2. Fallback to config values when flags are omitted
    captured_kwargs.clear()
    monkeypatch.setattr(sys, "argv", ["shotgen-gpu", "-c", str(cfg_file)])
    main()
    assert captured_kwargs["source_wavelet_mode"] == "impulse"
    assert captured_kwargs["wavelet_epsilon"] == pytest.approx(0.05)
    assert captured_kwargs["wavelet_f_max"] == pytest.approx(45.0)

    # 3. JSON null / "null" values fall back cleanly to defaults
    cfg_null = {
        "task": "rtm",
        "dataset_dir": str(tmp_path),
        "source_wavelet_mode": None,
        "wavelet_epsilon": None,
        "wavelet_f_max": "null",
        "output_dir": str(tmp_path / "out"),
    }
    cfg_null_file = tmp_path / "rtm_null_config.json"
    with open(cfg_null_file, "w") as f:
        json.dump(cfg_null, f)

    captured_kwargs.clear()
    monkeypatch.setattr(sys, "argv", ["shotgen-gpu", "-c", str(cfg_null_file)])
    main()
    assert captured_kwargs["source_wavelet_mode"] == "ricker"
    assert captured_kwargs["wavelet_epsilon"] == pytest.approx(1e-2)
    assert captured_kwargs["wavelet_f_max"] is None
