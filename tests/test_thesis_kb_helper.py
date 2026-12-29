"""Unit tests for the thesis-kb helper CLI and SessionStart nudge hook."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HELPER_PATH = REPO_ROOT / ".agents" / "skills" / "thesis-kb" / "scripts" / "kb_helper.py"
NUDGE_PATH = REPO_ROOT / ".agents" / "scripts" / "thesis_kb_nudge.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location("kb_helper", HELPER_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kb_helper = _load_helper()


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)


def _commit_file(repo_dir: Path, rel_path: str, content: str, message: str) -> str:
    target = repo_dir / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", rel_path], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=repo_dir, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_classify_commit_and_suggest_topic():
    assert kb_helper.classify_commit("style(lint): auto-apply ruff lint fixes", ["a.py"])[0] == "skip"
    assert kb_helper.classify_commit("chore(deps): bump devito", ["pyproject.toml"])[0] == "skip"
    assert kb_helper.classify_commit("chore: update gitignore", [".gitignore"])[0] == "skip"

    assert (
        kb_helper.classify_commit(
            "feat(scripts): add de-trended compaction to fpb_velmodel",
            ["scripts/fpb_velmodel.py"],
        )[0]
        == "scientific"
    )
    assert (
        kb_helper.classify_commit(
            "chore(config): update CA30009 moho config",
            ["examples/configs/ca30009.json"],
        )[0]
        == "scientific"
    )

    assert kb_helper.suggest_topic(["packages/shotgen-gpu/src/shotgen_gpu/engine/rtm.py"], "fix rtm") == "rtm"
    assert kb_helper.suggest_topic(["packages/shotgen-core/src/shotgen/migration/kirchhoff.py"], "perf") == "kirchhoff"
    assert kb_helper.suggest_topic(["scripts/fpb_velmodel.py"], "compaction") == "velocity_models"
    assert kb_helper.suggest_topic(["packages/shotgen-gpu/src/shotgen_gpu/engine/solver.py"], "cfl") == "wave_simulation"
    assert kb_helper.suggest_topic(["packages/shotgen-core/src/shotgen/runner.py"], "vram estimator") == "hpc_and_engineering"


def test_search_bibtex_finds_existing_and_pending_keys(tmp_path: Path):
    ref_bib = tmp_path / "ref.bib"
    ref_bib.write_text(
        """
@ARTICLE{Baysal1983-ik,
  title     = "Reverse time migration",
  author    = "Baysal, Edip and Kosloff, Dan D and Sherwood, John W C",
  journal   = "Geophysics",
  year      =  1983
}

@BOOK{Yilmaz2001-us,
  title     = "Seismic Data Analysis",
  author    = "Yilmaz, Oz",
  publisher = "Society of Exploration Geophysicists",
  year      =  2001
}
""",
        encoding="utf-8",
    )
    pending_bib = tmp_path / "pending_refs.bib"
    pending_bib.write_text(
        """
@article{Clapp2009-rb,
  title   = {Reverse time migration with random boundaries},
  author  = {Clapp, Robert G.},
  journal = {SEG Technical Program Expanded Abstracts},
  year    = {2009}
}
""",
        encoding="utf-8",
    )

    matches = kb_helper.search_bibtex([ref_bib, pending_bib], "reverse time migration random")
    keys = [m["key"] for m in matches]
    assert "Clapp2009-rb" in keys
    assert "Baysal1983-ik" in keys
    assert keys[0] == "Clapp2009-rb"


def test_pending_and_mark_processed_preserves_index_content(tmp_path: Path):
    repo_dir = tmp_path / "shotgen"
    thesis_dir = tmp_path / "munmscthesis"
    repo_dir.mkdir()
    kb_dir = thesis_dir / "notes" / "code_kb"
    kb_dir.mkdir(parents=True)

    index_md = kb_dir / "index.md"
    index_md.write_text(
        "# Custom Header\n\nManual note preserved.\n\n"
        "<!-- AUTO-TABLE-START -->\nold\n<!-- AUTO-TABLE-END -->\n\n"
        "Footer preserved.\n",
        encoding="utf-8",
    )

    _init_git_repo(repo_dir)
    sha1 = _commit_file(repo_dir, "scripts/fpb_velmodel.py", "x = 1\n", "feat(scripts): compaction model")
    _commit_file(repo_dir, "scripts/fpb_velmodel.py", "x = 1  # fmt\n", "style(lint): auto-apply ruff lint fixes")
    sha2 = _commit_file(repo_dir, "packages/shotgen-gpu/src/shotgen_gpu/engine/rtm.py", "y = 2\n", "feat(rtm): random boundaries")

    pending, _ = kb_helper.get_pending_commits(repo_dir, thesis_dir, backfill=True)
    assert [c["sha"] for c in pending] == [sha2, sha1]

    rc = kb_helper.main(
        [
            "--repo-dir",
            str(repo_dir),
            "--thesis-dir",
            str(thesis_dir),
            "mark-processed",
            "--commits",
            sha1,
            "--entry",
            "entries/2026-11-27_compaction.md",
            "--title",
            "De-trended Compaction",
            "--topic",
            "velocity_models",
            "--date",
            "2026-11-27",
            "--citation-status",
            "verified",
            "--bib-keys",
            "Yilmaz2001-us",
        ]
    )
    assert rc == 0

    updated_index = index_md.read_text(encoding="utf-8")
    assert "Manual note preserved." in updated_index
    assert "Footer preserved." in updated_index
    assert r"[[2026-11-27_compaction\|De-trended Compaction]]" in updated_index
    assert "[[velocity_models]]" in updated_index

    state = json.loads((kb_dir / ".state.json").read_text(encoding="utf-8"))
    assert sha1 in state["logged_commits"]

    pending_after, _ = kb_helper.get_pending_commits(repo_dir, thesis_dir, backfill=False)
    assert [c["sha"] for c in pending_after] == [sha2]


def test_session_start_nudge_hook_contract(tmp_path: Path):
    # When pointing to a non-git directory with no helper, hook must fail open with {}
    proc = subprocess.run(
        [sys.executable, str(NUDGE_PATH)],
        input=json.dumps({"cwd": str(tmp_path), "hookEventName": "SessionStart"}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == {}

    # When pointing to the real shotgen repo, hook must emit valid JSON
    proc_real = subprocess.run(
        [sys.executable, str(NUDGE_PATH)],
        input=json.dumps({"cwd": str(REPO_ROOT), "hookEventName": "SessionStart"}),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc_real.stdout)
    assert isinstance(parsed, dict)
    if "injectSteps" in parsed:
        msg = parsed["injectSteps"][0]["systemMessage"]
        assert "user_markdown" in msg["metadata"]
