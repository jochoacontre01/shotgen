"""Fast end-to-end CPU-only regression tests for shotgen-core, shotgen-gpu, and all migration algorithms."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from shotgen import GeoModel, ShotRecord
from shotgen.migration import KirchhoffMigration

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tiny_cpu_dataset(tmp_path_factory):
    """Generate a compact 2-shot synthetic dataset on CPU for fast migration smoke tests."""
    dataset_dir = tmp_path_factory.mktemp("tiny_cpu_dataset")
    nx, nz = 30, 24
    dx, dz = 10.0, 10.0

    geo = GeoModel(nx=nx, nz=nz, v_base=2000.0)
    vp = geo.layered()

    shot_rec = ShotRecord(
        nx=nx,
        nz=nz,
        dx=dx,
        dz=dz,
        n_sources=2,
        n_receivers=4,
        f0=30.0,
        src_origin=(60.0, 10.0),
        rec_origin=(40.0, 10.0),
        group_offset=40.0,
        shot_offset=80.0,
        gather="cmp",
        smooth=2.0,
        fd_order=4,
        n_damping=10,
        engine="pylops",
        device="auto",
    )
    shot_rec.set_model(vp)
    shots = shot_rec.run(ms=100.0)
    assert shots.shape[0] == 2
    assert shots.shape[1] == 4
    assert np.all(np.isfinite(shots))
    assert np.max(np.abs(shots)) > 0.0

    shot_rec.save_shot(str(dataset_dir))
    return dataset_dir


def test_cpu_fallback_when_no_gpu_available():
    """Verify detect_device and configure_devito_device cleanly use CPU when no GPU/nvc++ exists."""
    code = """
import shutil, warnings
from shotgen_gpu.config import configure_devito_device, detect_device

orig_which = shutil.which
shutil.which = lambda cmd, *a, **kw: None if cmd in ("nvc++", "nvc", "nvidia-smi") else orig_which(cmd, *a, **kw)

assert detect_device() == "cpu"
assert configure_devito_device("auto") == "cpu"
assert configure_devito_device("cpu") == "cpu"
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    dev = configure_devito_device("cuda")
    assert dev == "cpu"
    assert len(caught) >= 1
print("CPU_FALLBACK_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Subprocess failed:\n{res.stdout}\n{res.stderr}"
    assert "CPU_FALLBACK_OK" in res.stdout


def test_shotrecord_devito_subprocess_on_cpu(tmp_path):
    """Verify ShotRecord(engine='devito', device='auto') succeeds via isolated subprocess on CPU."""
    nx, nz = 30, 24
    geo = GeoModel(nx=nx, nz=nz, v_base=2000.0)
    vp = geo.layered()

    shot_rec = ShotRecord(
        nx=nx,
        nz=nz,
        dx=10.0,
        dz=10.0,
        n_sources=1,
        n_receivers=4,
        f0=20.0,
        src_origin=(100.0, 10.0),
        rec_origin=(60.0, 10.0),
        group_offset=40.0,
        shot_offset=40.0,
        gather="cmp",
        smooth=2.0,
        fd_order=4,
        n_damping=10,
        engine="devito",
        device="auto",
    )
    shot_rec.set_model(vp)
    shots = shot_rec.run(ms=40.0)
    assert shots.shape[0] == 1
    assert shots.shape[1] == 4
    assert np.all(np.isfinite(shots))
    assert np.max(np.abs(shots)) > 0.0


def test_shotgen_gpu_cli_simulation_rtm_and_estimate_on_cpu(tmp_path):
    """Verify shotgen-gpu CLI runs --estimate-time, simulation, and RTM cleanly on CPU."""
    sim_dir = tmp_path / "cli_sim_out"
    sim_cfg = {
        "task": "simulation",
        "nx": 30,
        "nz": 24,
        "dx": 10.0,
        "dz": 10.0,
        "n_sources": 1,
        "n_receivers": 4,
        "f0": 20.0,
        "ms": 40.0,
        "fd_order": 4,
        "n_damping": 10,
        "smooth": 2.0,
        "src_origin": [100.0, 10.0],
        "rec_origin": [60.0, 10.0],
        "group_offset": 40.0,
        "shot_offset": 40.0,
        "gather": "cmp",
        "device": "auto",
        "output_dir": str(sim_dir),
    }
    sim_cfg_path = tmp_path / "sim_cfg.json"
    sim_cfg_path.write_text(json.dumps(sim_cfg), encoding="utf-8")

    # 1. --estimate-time dry-run
    est_res = subprocess.run(
        [sys.executable, "-m", "shotgen_gpu.cli", "--config", str(sim_cfg_path), "--estimate-time"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert est_res.returncode == 0, f"--estimate-time failed:\n{est_res.stdout}\n{est_res.stderr}"
    assert "Runtime Estimate" in est_res.stdout

    # 2. Forward simulation
    sim_res = subprocess.run(
        [sys.executable, "-m", "shotgen_gpu.cli", "--config", str(sim_cfg_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sim_res.returncode == 0, f"shotgen-gpu simulation failed:\n{sim_res.stdout}\n{sim_res.stderr}"
    assert (sim_dir / "traces.segy").is_file()
    assert (sim_dir / "smooth_velocity.segy").is_file()
    assert (sim_dir / "metadata.h5").is_file()

    # 3. RTM via shotgen-gpu CLI
    rtm_out_dir = tmp_path / "cli_rtm_out"
    rtm_cfg = {
        "task": "rtm",
        "dataset_dir": str(sim_dir),
        "nbl": 10,
        "space_order": 4,
        "device": "auto",
        "output_dir": str(rtm_out_dir),
    }
    rtm_cfg_path = tmp_path / "rtm_cfg.json"
    rtm_cfg_path.write_text(json.dumps(rtm_cfg), encoding="utf-8")

    rtm_res = subprocess.run(
        [sys.executable, "-m", "shotgen_gpu.cli", "--config", str(rtm_cfg_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rtm_res.returncode == 0, f"shotgen-gpu RTM failed:\n{rtm_res.stdout}\n{rtm_res.stderr}"
    rtm_files = list(rtm_out_dir.glob("*_rtm_image.npy"))
    assert len(rtm_files) == 1
    img = np.load(rtm_files[0])
    assert np.all(np.isfinite(img))
    assert np.max(np.abs(img)) > 0.0


def test_kirchhoff_migration_on_cpu(tiny_cpu_dataset):
    """Verify KirchhoffMigration executes cleanly on CPU and produces a valid depth image."""
    migrator = KirchhoffMigration(
        dataset_dir=str(tiny_cpu_dataset),
        smooth_sigma=2.0,
        cli=True,
        n_jobs=1,
        batch_size=2,
    )
    image = migrator.run()
    assert image.shape == (30, 24)
    assert np.all(np.isfinite(image))
    assert np.max(np.abs(image)) > 0.0


def test_pytorch_deepwave_rtm_on_cpu(tiny_cpu_dataset):
    """Verify PyTorch/Deepwave ReverseTimeMigrationGPU runs on CPU in an isolated process."""
    code = f"""
import warnings
import numpy as np
import torch
from shotgen.migration import ReverseTimeMigrationGPU

# Simulate a non-GPU environment so this test passes identically on CPU and GPU machines
torch.cuda.is_available = lambda: False

# 1. From dataset_dir on CPU (device='auto')
rtm = ReverseTimeMigrationGPU(dataset_dir={str(tiny_cpu_dataset)!r}, device="auto")
assert rtm.device == "cpu"
img = rtm.run(epochs=1)
assert img.shape == (30, 24)
assert np.all(np.isfinite(img))

# 2. Explicit device='cuda' falls back cleanly with warning on non-GPU systems
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    rtm_fallback = ReverseTimeMigrationGPU(dataset_dir={str(tiny_cpu_dataset)!r}, device="cuda")
    assert rtm_fallback.device == "cpu"
    assert len(caught) >= 1
print("PYTORCH_RTM_CPU_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"PyTorch/Deepwave RTM subprocess failed:\n{res.stdout}\n{res.stderr}"
    assert "PYTORCH_RTM_CPU_OK" in res.stdout


def test_rtm_wavefield_animation_simulation_on_cpu(tiny_cpu_dataset):
    """Verify examples/rtm_wavefield_animation.py simulation step runs cleanly on CPU."""
    code = f"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path({str(REPO_ROOT / "examples")!r})))
from rtm_wavefield_animation import run_rtm_animation_simulation

res = run_rtm_animation_simulation(
    dataset_dir=Path({str(tiny_cpu_dataset)!r}),
    source_indices=[0],
    step_ms=10.0,
    nbl=10,
    space_order=4,
    device="auto",
)
assert res["u"].shape[1:] == (30, 24)
assert res["v"].shape[1:] == (30, 24)
assert res["prod"].shape[1:] == (30, 24)
assert np.all(np.isfinite(res["u"]))
assert np.all(np.isfinite(res["v"]))
print("RTM_ANIMATION_CPU_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"RTM animation subprocess failed:\n{res.stdout}\n{res.stderr}"
    assert "RTM_ANIMATION_CPU_OK" in res.stdout
