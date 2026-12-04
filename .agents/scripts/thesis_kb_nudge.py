#!/usr/bin/env python3
"""Lightweight SessionStart hook that reminds the user of unlogged scientific commits.

Reads the Antigravity hook JSON payload from stdin, checks pending commit count via
kb_helper.py, and emits an inline user_markdown notice if any scientific commits are
pending. Always fails open (exits 0 with {}) so it never blocks or disrupts a session.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    try:
        raw_stdin = sys.stdin.read().strip()
        payload = json.loads(raw_stdin) if raw_stdin else {}
    except (json.JSONDecodeError, OSError, ValueError):
        payload = {}

    cwd = payload.get("cwd")
    repo_root = Path(cwd).resolve() if cwd else Path(__file__).resolve().parents[2]
    helper = repo_root / ".agents" / "skills" / "thesis-kb" / "scripts" / "kb_helper.py"

    if not helper.exists():
        print("{}")
        return 0

    try:
        proc = subprocess.run(
            [sys.executable, str(helper), "--repo-dir", str(repo_root), "pending", "--count"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode != 0:
            print("{}")
            return 0
        count = int(proc.stdout.strip())
    except (subprocess.SubprocessError, OSError, ValueError):
        print("{}")
        return 0

    if count <= 0:
        print("{}")
        return 0

    noun = "commit" if count == 1 else "commits"
    notice = (
        f"> **Thesis KB**: {count} unlogged scientific {noun} pending in `shotgen`. "
        "Ask me to run `thesis-kb` whenever you want to document and cite them."
    )
    output = {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": "",
                    "metadata": {
                        "user_markdown": notice,
                    },
                }
            }
        ]
    }
    print(json.dumps(output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
