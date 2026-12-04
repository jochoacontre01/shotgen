#!/usr/bin/env python3
"""Helper CLI for the thesis-kb Antigravity skill.

Pure Python 3 standard-library utility that:
  - Inspects shotgen git history and classifies scientific vs. noise commits
  - Searches ../../munmscthesis/thesis/ref.bib and pending_refs.bib
  - Tracks logged/skipped commits in notes/code_kb/.state.json
  - Regenerates the summary table in notes/code_kb/index.md
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

AUTO_TABLE_START = "<!-- AUTO-TABLE-START -->"
AUTO_TABLE_END = "<!-- AUTO-TABLE-END -->"

SKIP_SUBJECT_PATTERNS = [
    re.compile(r"^(style|lint)(\([^)]*\))?:", re.IGNORECASE),
    re.compile(r"^chore\((lint|format|deps|ci|release)\):", re.IGNORECASE),
    re.compile(r"^merge\s+", re.IGNORECASE),
    re.compile(r"^auto-apply ruff", re.IGNORECASE),
    re.compile(r"^initial commit$", re.IGNORECASE),
]

NOISE_ONLY_FILES = {
    ".gitignore",
    ".gitattributes",
    ".pre-commit-config.yaml",
    ".ruff.toml",
    "ruff.toml",
}

BINARY_EXTENSIONS = (
    ".npy",
    ".npz",
    ".h5",
    ".hdf5",
    ".sgy",
    ".segy",
    ".png",
    ".jpg",
    ".jpeg",
    ".mp4",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
)

TOPIC_RULES: list[tuple[str, list[str]]] = [
    ("rtm", ["rtm", "random_boundar", "imaging_condition", "reverse_time"]),
    ("kirchhoff", ["kirchhoff", "fmm", "traveltime", "psdm", "kpstm"]),
    (
        "velocity_models",
        [
            "velmodel",
            "models.py",
            "fpb",
            "compaction",
            "slowness",
            "marmousi",
            "sigsbee",
            "bpsalt",
            "ca30009",
            "examples/configs/",
        ],
    ),
    (
        "wave_simulation",
        [
            "shotgen_gpu/engine/",
            "sampleshot",
            "ricker",
            "wavefield",
            "born",
            "dispersion",
            "cfl",
            "forward",
        ],
    ),
    (
        "hpc_and_engineering",
        [
            "vram",
            "estimator",
            "runner.py",
            "pylogger",
            "io/",
            "segy",
            "cli.py",
            "config.py",
            "utils.py",
            "check_config",
            "video",
            "benchmark",
        ],
    ),
]


def run_git(repo_dir: Path, args: list[str], check: bool = True) -> str:
    """Run a git command in repo_dir and return stdout."""
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (code {proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout


def resolve_repo_root(repo_arg: str | None) -> Path:
    """Resolve the shotgen repository root."""
    if repo_arg:
        return Path(repo_arg).resolve()
    try:
        out = run_git(Path.cwd(), ["rev-parse", "--show-toplevel"]).strip()
        if out:
            return Path(out).resolve()
    except RuntimeError:
        pass
    return Path.cwd().resolve()


def resolve_thesis_root(repo_root: Path, thesis_arg: str | None) -> Path:
    """Resolve the munmscthesis repository root."""
    if thesis_arg:
        return Path(thesis_arg).resolve()
    env_dir = os.environ.get("THESIS_REPO_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return (repo_root / ".." / ".." / "munmscthesis").resolve()


def kb_dir_for(thesis_root: Path) -> Path:
    return thesis_root / "notes" / "code_kb"


def state_path_for(thesis_root: Path) -> Path:
    return kb_dir_for(thesis_root) / ".state.json"


def default_state(repo_root: Path) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source_repo": str(repo_root),
        "last_synced_commit": None,
        "logged_commits": {},
        "skipped_commits": {},
        "entries": [],
    }


def load_state(thesis_root: Path, repo_root: Path) -> dict[str, Any]:
    path = state_path_for(thesis_root)
    if not path.exists():
        return default_state(repo_root)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    data.setdefault("schema_version", 1)
    data.setdefault("logged_commits", {})
    data.setdefault("skipped_commits", {})
    data.setdefault("entries", [])
    return data


def save_state(thesis_root: Path, state: dict[str, Any]) -> None:
    path = state_path_for(thesis_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, sort_keys=False)
        fh.write("\n")
    tmp.replace(path)


def classify_commit(subject: str, files: list[str]) -> tuple[str, str]:
    """Classify a commit as ('scientific', reason) or ('skip', reason)."""
    subj = subject.strip()
    for pat in SKIP_SUBJECT_PATTERNS:
        if pat.search(subj):
            return ("skip", f"matched noise pattern: {pat.pattern}")

    if files and all(Path(f).name in NOISE_ONLY_FILES for f in files):
        return ("skip", "touches only repository housekeeping files")

    if subj.lower().startswith("chore") and files:
        touches_science = any(
            f.startswith(("packages/", "scripts/", "examples/configs/"))
            or f.endswith((".py", ".json", ".yaml", ".yml"))
            for f in files
        )
        if not touches_science:
            return ("skip", "non-code chore commit")

    return ("scientific", "methodological/code change")


def suggest_topic(files: list[str], subject: str) -> str:
    """Suggest an Obsidian topic MOC based on changed files and commit subject."""
    haystack = " ".join([subject.lower(), *(f.lower() for f in files)])
    for topic, keywords in TOPIC_RULES:
        if any(kw in haystack for kw in keywords):
            return topic
    return "hpc_and_engineering"


def list_commits(
    repo_root: Path,
    rev_range: str = "HEAD",
    max_count: int | None = None,
) -> list[dict[str, Any]]:
    """Return commits with metadata and changed file paths."""
    args = [
        "log",
        rev_range,
        "--no-merges",
        "--date=short",
        "--format=__COMMIT__%n%H%x1f%h%x1f%ad%x1f%s",
        "--name-only",
    ]
    if max_count is not None:
        args.insert(2, f"-n{max_count}")

    raw = run_git(repo_root, args)
    commits: list[dict[str, Any]] = []
    for block in raw.split("__COMMIT__\n"):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        header = lines[0].split("\x1f")
        if len(header) < 4:
            continue
        full_sha, short_sha, date_str, subject = header[0], header[1], header[2], header[3]
        files = [ln.strip() for ln in lines[1:] if ln.strip()]
        category, reason = classify_commit(subject, files)
        commits.append(
            {
                "sha": full_sha,
                "short_sha": short_sha,
                "date": date_str,
                "subject": subject,
                "files": files,
                "classification": category,
                "reason": reason,
                "suggested_topic": suggest_topic(files, subject),
            }
        )
    return commits


def is_tracked(commit_sha: str, short_sha: str, mapping: dict[str, Any]) -> bool:
    return commit_sha in mapping or short_sha in mapping


def get_pending_commits(
    repo_root: Path,
    thesis_root: Path,
    backfill: bool = False,
    since: str | None = None,
    limit: int | None = None,
    include_skipped: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    state = load_state(thesis_root, repo_root)
    logged = state.get("logged_commits", {})
    skipped = state.get("skipped_commits", {})
    last_synced = state.get("last_synced_commit")

    if since:
        rev_range = f"{since}..HEAD"
        effective_limit = limit
    elif backfill:
        rev_range = "HEAD"
        effective_limit = limit
    elif last_synced:
        # Verify last_synced exists in this repo before using range
        check = run_git(repo_root, ["cat-file", "-t", last_synced], check=False).strip()
        rev_range = f"{last_synced}..HEAD" if check == "commit" else "HEAD"
        effective_limit = limit
    else:
        rev_range = "HEAD"
        effective_limit = limit if limit is not None else 15

    commits = list_commits(repo_root, rev_range=rev_range, max_count=effective_limit)
    pending: list[dict[str, Any]] = []
    for c in commits:
        if is_tracked(c["sha"], c["short_sha"], logged):
            continue
        if is_tracked(c["sha"], c["short_sha"], skipped):
            continue
        if c["classification"] == "skip" and not include_skipped:
            continue
        pending.append(c)

    meta = {
        "mode": "backfill" if backfill else ("since" if since else "incremental"),
        "rev_range": rev_range,
        "last_synced_commit": last_synced,
        "scanned": len(commits),
        "pending_count": len(pending),
    }
    return pending, meta


def parse_bibtex_file(path: Path) -> list[dict[str, str]]:
    """Parse BibTeX entries from a .bib file using a brace-balanced scanner."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    entries: list[dict[str, str]] = []
    entry_start = re.compile(r"@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,")
    pos = 0
    while True:
        match = entry_start.search(text, pos)
        if not match:
            break
        entry_type = match.group(1).lower()
        key = match.group(2).strip()
        brace_depth = 1
        idx = match.end()
        while idx < len(text) and brace_depth > 0:
            ch = text[idx]
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
            idx += 1
        body = text[match.end() : idx - 1]
        pos = idx

        if entry_type in ("comment", "preamble", "string"):
            continue

        fields: dict[str, str] = {
            "type": entry_type,
            "key": key,
            "source": path.name,
        }
        field_pat = re.compile(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|\d+)", re.DOTALL)
        for fm in field_pat.finditer(body):
            fname = fm.group(1).lower()
            fval = fm.group(2).strip()
            if (fval.startswith("{") and fval.endswith("}")) or (
                fval.startswith('"') and fval.endswith('"')
            ):
                fval = fval[1:-1]
            fval = re.sub(r"\s+", " ", fval).strip()
            fields[fname] = fval
        entries.append(fields)
    return entries


def search_bibtex(bib_paths: list[Path], query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Search parsed BibTeX entries by keyword overlap."""
    tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9_-]+", query) if len(t) >= 2]
    if not tokens:
        return []

    scored: list[tuple[int, dict[str, str]]] = []
    for path in bib_paths:
        for entry in parse_bibtex_file(path):
            score = 0
            key_l = entry.get("key", "").lower()
            title_l = entry.get("title", "").lower()
            author_l = entry.get("author", "").lower()
            journal_l = (entry.get("journal", "") + " " + entry.get("booktitle", "")).lower()
            abstract_l = entry.get("abstract", "").lower()
            year_l = entry.get("year", "").lower()

            for tok in tokens:
                if tok in key_l:
                    score += 5
                if tok in title_l:
                    score += 4
                if tok in author_l:
                    score += 4
                if tok == year_l:
                    score += 3
                if tok in journal_l:
                    score += 2
                if tok in abstract_l:
                    score += 1
            if score > 0:
                scored.append((score, entry))

    scored.sort(key=lambda item: (-item[0], item[1].get("key", "")))
    results: list[dict[str, Any]] = []
    for score, entry in scored[:limit]:
        results.append(
            {
                "score": score,
                "key": entry.get("key", ""),
                "source": entry.get("source", ""),
                "type": entry.get("type", ""),
                "year": entry.get("year", ""),
                "author": entry.get("author", ""),
                "title": entry.get("title", ""),
                "journal": entry.get("journal") or entry.get("booktitle") or entry.get("publisher", ""),
                "doi": entry.get("doi", ""),
            }
        )
    return results


def regenerate_index_table(thesis_root: Path, state: dict[str, Any]) -> None:
    """Regenerate the auto-maintained markdown table inside index.md."""
    index_path = kb_dir_for(thesis_root) / "index.md"
    entries = state.get("entries", [])
    rows = [
        "| Date | Entry | Topic | Commits | Citation Status |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    if not entries:
        rows.append("| — | *No entries logged yet* | — | — | — |")
    else:
        sorted_entries = sorted(entries, key=lambda e: (e.get("date", ""), e.get("entry", "")), reverse=True)
        for item in sorted_entries:
            entry_rel = item.get("entry", "")
            stem = Path(entry_rel).stem
            title = item.get("title", stem)
            topic = item.get("topic", "")
            commits = ", ".join(f"`{c[:7]}`" for c in item.get("commits", []))
            cstatus = item.get("citation_status", "draft")
            rows.append(
                f"| {item.get('date', '')} | [[{stem}\\|{title}]] | [[{topic}]] | {commits} | `{cstatus}` |"
            )

    table_block = f"{AUTO_TABLE_START}\n" + "\n".join(rows) + f"\n{AUTO_TABLE_END}"

    if not index_path.exists():
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(f"# Thesis Code Knowledge Base\n\n{table_block}\n", encoding="utf-8")
        return

    content = index_path.read_text(encoding="utf-8")
    pattern = re.compile(
        re.escape(AUTO_TABLE_START) + r".*?" + re.escape(AUTO_TABLE_END),
        re.DOTALL,
    )
    if pattern.search(content):
        new_content = pattern.sub(table_block, content, count=1)
    else:
        new_content = content.rstrip() + "\n\n## Logged Entries\n\n" + table_block + "\n"
    index_path.write_text(new_content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def cmd_pending(args: argparse.Namespace, repo_root: Path, thesis_root: Path) -> int:
    pending, meta = get_pending_commits(
        repo_root=repo_root,
        thesis_root=thesis_root,
        backfill=args.backfill,
        since=args.since,
        limit=args.limit,
        include_skipped=args.include_skipped,
    )

    if args.count:
        print(len(pending))
        return 0

    if args.json:
        print(json.dumps({"meta": meta, "commits": pending}, indent=2))
        return 0

    print(
        f"Mode: {meta['mode']} | Range: {meta['rev_range']} | "
        f"Scanned: {meta['scanned']} | Pending scientific: {len(pending)}"
    )
    if not pending:
        print("No pending scientific commits found.")
        return 0

    if args.group_by_topic:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for c in pending:
            grouped.setdefault(c["suggested_topic"], []).append(c)
        for topic in sorted(grouped):
            items = grouped[topic]
            print(f"\n## {topic} ({len(items)} commits)")
            for c in items:
                print(f"  - {c['short_sha']} ({c['date']}): {c['subject']}")
    else:
        for c in pending:
            print(
                f"  - {c['short_sha']} ({c['date']}) [{c['suggested_topic']}]: {c['subject']}"
            )
    return 0


def cmd_inspect(args: argparse.Namespace, repo_root: Path, _thesis_root: Path) -> int:
    target = args.rev.strip()
    if "," in target:
        revs = [r.strip() for r in target.split(",") if r.strip()]
    else:
        revs = [target]

    exclude_specs = [f":(exclude)*{ext}" for ext in BINARY_EXTENSIONS]
    max_lines = args.max_diff_lines

    for rev in revs:
        if ".." in rev:
            header = run_git(repo_root, ["log", rev, "--date=short", "--format=%h (%ad) %s%n%b"])
            stat = run_git(repo_root, ["diff", "--stat", rev])
            diff = run_git(repo_root, ["diff", rev, "--", ".", *exclude_specs])
        else:
            header = run_git(
                repo_root,
                ["show", "-s", "--date=short", "--format=Commit: %H%nDate: %ad%nSubject: %s%n%n%b", rev],
            )
            stat = run_git(repo_root, ["show", "--stat", "--format=", rev])
            diff = run_git(repo_root, ["show", "--format=", rev, "--", ".", *exclude_specs])

        print("=" * 72)
        print(header.strip())
        print("\n--- Diff Stat ---")
        print(stat.strip())
        print("\n--- Diff ---")
        diff_lines = diff.splitlines()
        if len(diff_lines) > max_lines:
            print("\n".join(diff_lines[:max_lines]))
            print(f"\n... [truncated {len(diff_lines) - max_lines} lines; use --max-diff-lines to increase] ...")
        else:
            print(diff.strip())
    return 0


def cmd_search_bib(args: argparse.Namespace, _repo_root: Path, thesis_root: Path) -> int:
    bib_paths: list[Path] = []
    if args.bib_path:
        bib_paths.append(Path(args.bib_path).resolve())
    else:
        bib_paths.append(thesis_root / "thesis" / "ref.bib")
        bib_paths.append(kb_dir_for(thesis_root) / "pending_refs.bib")

    matches = search_bibtex(bib_paths, args.query, limit=args.limit)
    if args.json:
        print(json.dumps(matches, indent=2))
        return 0

    if not matches:
        print(f"No bibliography matches for query: {args.query!r}")
        return 0

    for m in matches:
        cite = f"\\parencite{{{m['key']}}}"
        print(
            f"- [{m['source']}] {cite} ({m['year']}) — {m['title']} | {m['author']} "
            f"{'| ' + m['journal'] if m['journal'] else ''}"
        )
    return 0


def cmd_mark_processed(args: argparse.Namespace, repo_root: Path, thesis_root: Path) -> int:
    state = load_state(thesis_root, repo_root)
    logged = state.setdefault("logged_commits", {})
    skipped = state.setdefault("skipped_commits", {})
    entries = state.setdefault("entries", [])

    def resolve_sha(ref: str) -> str:
        return run_git(repo_root, ["rev-parse", ref.strip()]).strip()

    commit_shas: list[str] = []
    if args.commits:
        for raw in args.commits.split(","):
            if raw.strip():
                sha = resolve_sha(raw)
                commit_shas.append(sha)
                logged[sha] = args.entry

    if args.skip:
        for raw in args.skip.split(","):
            if raw.strip():
                sha = resolve_sha(raw)
                skipped[sha] = args.skip_reason or "non-scientific"

    if args.entry and commit_shas:
        entry_date = args.date or dt.date.today().isoformat()
        bib_keys = [k.strip() for k in (args.bib_keys or "").split(",") if k.strip()]
        pending_keys = [k.strip() for k in (args.pending_bib_keys or "").split(",") if k.strip()]
        record = {
            "date": entry_date,
            "entry": args.entry,
            "title": args.title or Path(args.entry).stem,
            "topic": args.topic or "hpc_and_engineering",
            "commits": commit_shas,
            "citation_status": args.citation_status or "verified",
            "bib_keys": bib_keys,
            "pending_bib_keys": pending_keys,
        }
        # Replace existing record for same entry path if updating
        entries[:] = [e for e in entries if e.get("entry") != args.entry]
        entries.append(record)

    if args.advance_cursor:
        state["last_synced_commit"] = resolve_sha(args.advance_cursor)
    elif commit_shas and not state.get("last_synced_commit"):
        state["last_synced_commit"] = commit_shas[0]

    save_state(thesis_root, state)
    regenerate_index_table(thesis_root, state)
    print(
        f"Updated state ({len(commit_shas)} logged, {len(args.skip.split(',')) if args.skip else 0} skipped) "
        f"and regenerated {kb_dir_for(thesis_root) / 'index.md'}."
    )
    return 0


def cmd_status(args: argparse.Namespace, repo_root: Path, thesis_root: Path) -> int:
    state = load_state(thesis_root, repo_root)
    total_commits = int(run_git(repo_root, ["rev-list", "--count", "--no-merges", "HEAD"]).strip())
    pending_inc, meta_inc = get_pending_commits(repo_root, thesis_root, backfill=False)
    pending_all, _ = get_pending_commits(repo_root, thesis_root, backfill=True)

    ref_bib = thesis_root / "thesis" / "ref.bib"
    pending_bib = kb_dir_for(thesis_root) / "pending_refs.bib"
    ref_count = len(parse_bibtex_file(ref_bib))
    pending_bib_count = len(parse_bibtex_file(pending_bib))

    by_topic: dict[str, int] = {}
    for e in state.get("entries", []):
        t = e.get("topic", "unclassified")
        by_topic[t] = by_topic.get(t, 0) + 1

    payload = {
        "shotgen_repo": str(repo_root),
        "thesis_kb_dir": str(kb_dir_for(thesis_root)),
        "total_non_merge_commits": total_commits,
        "logged_commits": len(state.get("logged_commits", {})),
        "skipped_commits": len(state.get("skipped_commits", {})),
        "entries_count": len(state.get("entries", [])),
        "entries_by_topic": by_topic,
        "pending_incremental": len(pending_inc),
        "pending_backfill_total": len(pending_all),
        "last_synced_commit": state.get("last_synced_commit"),
        "ref_bib_entries": ref_count,
        "pending_refs_entries": pending_bib_count,
        "incremental_range": meta_inc["rev_range"],
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print("Thesis Knowledge Base Status")
    print("=" * 40)
    print(f"Source repo:            {payload['shotgen_repo']}")
    print(f"KB directory:           {payload['thesis_kb_dir']}")
    print(f"Total commits (HEAD):   {payload['total_non_merge_commits']}")
    print(f"Logged commits:         {payload['logged_commits']}")
    print(f"Skipped commits:        {payload['skipped_commits']}")
    print(f"KB entries:             {payload['entries_count']} ({by_topic or 'none'})")
    print(f"Pending (incremental):  {payload['pending_incremental']} (range: {payload['incremental_range']})")
    print(f"Pending (all history):  {payload['pending_backfill_total']}")
    print(f"thesis/ref.bib:         {payload['ref_bib_entries']} entries")
    print(f"pending_refs.bib:       {payload['pending_refs_entries']} entries")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Thesis Knowledge Base helper CLI")
    parser.add_argument("--repo-dir", help="Path to shotgen git repository")
    parser.add_argument("--thesis-dir", help="Path to munmscthesis repository")

    sub = parser.add_subparsers(dest="command", required=True)

    p_pending = sub.add_parser("pending", help="List unlogged scientific commits")
    p_pending.add_argument("--backfill", action="store_true", help="Scan full git history")
    p_pending.add_argument("--since", help="Scan commits after this git revision")
    p_pending.add_argument("--limit", type=int, help="Limit number of commits scanned")
    p_pending.add_argument("--group-by-topic", action="store_true", help="Group output by suggested topic")
    p_pending.add_argument("--include-skipped", action="store_true", help="Include auto-skipped noise commits")
    p_pending.add_argument("--count", action="store_true", help="Print only the integer count")
    p_pending.add_argument("--json", action="store_true", help="Emit JSON output")

    p_inspect = sub.add_parser("inspect", help="Inspect commit metadata and bounded diff")
    p_inspect.add_argument("rev", help="Commit SHA, comma-separated SHAs, or git range (a..b)")
    p_inspect.add_argument("--max-diff-lines", type=int, default=400, help="Maximum diff lines per rev")

    p_bib = sub.add_parser("search-bib", help="Search thesis/ref.bib and pending_refs.bib")
    p_bib.add_argument("query", help="Keywords, author name, year, or BibTeX key")
    p_bib.add_argument("--bib-path", help="Search a specific .bib file instead of defaults")
    p_bib.add_argument("--limit", type=int, default=10, help="Max results to display")
    p_bib.add_argument("--json", action="store_true", help="Emit JSON output")

    p_mark = sub.add_parser("mark-processed", help="Record processed/skipped commits and update index.md")
    p_mark.add_argument("--commits", help="Comma-separated commit SHAs logged in the entry")
    p_mark.add_argument("--entry", help="Relative entry path inside notes/code_kb/ (e.g. entries/2026-11-27_slug.md)")
    p_mark.add_argument("--title", help="Human-readable title for index.md")
    p_mark.add_argument("--topic", help="Topic MOC name (e.g. rtm, wave_simulation)")
    p_mark.add_argument("--date", help="ISO date YYYY-MM-DD (defaults to today)")
    p_mark.add_argument("--citation-status", default="verified", help="verified | needs-verification | engineering-decision")
    p_mark.add_argument("--bib-keys", help="Comma-separated keys already in thesis/ref.bib")
    p_mark.add_argument("--pending-bib-keys", help="Comma-separated keys staged in pending_refs.bib")
    p_mark.add_argument("--skip", help="Comma-separated commit SHAs to mark as skipped")
    p_mark.add_argument("--skip-reason", default="non-scientific", help="Reason for skipping commits")
    p_mark.add_argument("--advance-cursor", help="Explicitly set last_synced_commit to this revision (e.g. HEAD)")

    p_status = sub.add_parser("status", help="Show KB coverage and bibliography summary")
    p_status.add_argument("--json", action="store_true", help="Emit JSON output")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = resolve_repo_root(args.repo_dir)
    thesis_root = resolve_thesis_root(repo_root, args.thesis_dir)

    handlers = {
        "pending": cmd_pending,
        "inspect": cmd_inspect,
        "search-bib": cmd_search_bib,
        "mark-processed": cmd_mark_processed,
        "status": cmd_status,
    }
    return handlers[args.command](args, repo_root, thesis_root)


if __name__ == "__main__":
    sys.exit(main())
