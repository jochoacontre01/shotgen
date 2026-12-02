import subprocess
import sys
from pathlib import Path

import cmocean
import numpy as np
import pytest
from shotgen.migration.kirchhoff import KirchhoffMigration
from shotgen.sampleshot import ShotRecord
from shotgen.utils import resolve_cmap

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_resolve_cmap():
    assert resolve_cmap(None, default="turbo") == "turbo"
    assert resolve_cmap("seismic", default="turbo") == "seismic"
    assert resolve_cmap("balance_r") is cmocean.cm.balance_r
    assert resolve_cmap("cmo.balance") is cmocean.cm.balance
    assert resolve_cmap("cmocean.cm.balance_r") is cmocean.cm.balance_r


def test_kirchhoff_default_cmap_not_gray():
    vp = 2000.0 * np.ones((20, 20), dtype=np.float32)
    sources = np.array([[50.0, 10.0]])
    receivers = np.array([[60.0, 10.0]])
    mig = KirchhoffMigration(vp=vp, sources=sources, receivers=receivers, spacing=(10.0, 10.0), preview=False)
    assert mig.cmap == "turbo"
    assert mig.cmap not in ("gray", "grey", "gray_r", "grey_r")

    mig_custom = KirchhoffMigration(
        vp=vp, sources=sources, receivers=receivers, spacing=(10.0, 10.0), preview=False, cmap="viridis"
    )
    assert mig_custom.cmap == "viridis"


def test_shotrecord_show_methods_accept_cmap(monkeypatch):
    import matplotlib.axes
    import matplotlib.pyplot as plt

    recorded_cmaps = []
    orig_plt_imshow = plt.imshow
    orig_ax_imshow = matplotlib.axes.Axes.imshow

    def spy_plt_imshow(*args, **kwargs):
        recorded_cmaps.append(kwargs.get("cmap"))
        return orig_plt_imshow(*args, **kwargs)

    def spy_ax_imshow(self, *args, **kwargs):
        recorded_cmaps.append(kwargs.get("cmap"))
        return orig_ax_imshow(self, *args, **kwargs)

    monkeypatch.setattr(plt, "imshow", spy_plt_imshow)
    monkeypatch.setattr(matplotlib.axes.Axes, "imshow", spy_ax_imshow)

    shot = ShotRecord(nx=20, nz=20, n_sources=1, n_receivers=4, f0=20.0, dx=10.0, dz=10.0)
    vel = 2000.0 * np.ones((20, 20), dtype=np.float32)
    shot.set_model(vel)
    shot.show_model(cmap="viridis")
    assert recorded_cmaps[-1] == "viridis"

    shot.shot_run = np.zeros((1, 4, 20), dtype=np.float32)
    shot.show_shot(cmap="plasma")
    assert recorded_cmaps[-1] == "plasma"


@pytest.mark.parametrize(
    "script_rel",
    [
        "scripts/plot_segy.py",
        "scripts/view_array.py",
        "scripts/plot_bin_velocity.py",
        "scripts/create_velocity.py",
        "examples/rtm_from_data.py",
        "examples/rtm_debug_sources.py",
        "examples/kirchhoff_migration.py",
        "examples/wavefield_animation.py",
        "examples/rtm_wavefield_animation.py",
        "examples/cmp_stacking.py",
    ],
)
def test_scripts_help_includes_cmap(script_rel):
    script_path = REPO_ROOT / script_rel
    res = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"{script_rel} --help failed:\n{res.stderr}"
    assert "--cmap" in res.stdout, f"--cmap flag missing from {script_rel} --help"


@pytest.mark.parametrize("module_name", ["shotgen.cli", "shotgen_gpu.cli"])
def test_package_cli_help_includes_cmap(module_name):
    res = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"{module_name} --help failed:\n{res.stderr}"
    assert "--cmap" in res.stdout, f"--cmap flag missing from {module_name} --help"
