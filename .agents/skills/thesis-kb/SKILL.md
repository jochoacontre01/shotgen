---
name: thesis-kb
description: >-
  Distill git commits and code changes in shotgen into a topic-organized,
  Obsidian-friendly, peer-reviewed-cited Thesis Knowledge Base inside
  ../../munmscthesis/notes/code_kb/. Use when the user asks to log code
  changes for their thesis, sync or update the thesis knowledge base, backfill
  past shotgen commits into thesis notes, find peer-reviewed citations for a
  code decision, or draft thesis LaTeX sections from the knowledge base.
---

# Thesis Knowledge Base (`thesis-kb`)

Turn scientific and methodological changes in `shotgen` into structured Obsidian notes in `../../munmscthesis/notes/code_kb/`, backed by verified peer-reviewed literature and ready to synthesize into LaTeX (`\parencite{...}`).

## Core Rules

1. **Never auto-commit or push** in `../../munmscthesis/` unless the user explicitly asks.
2. **Never edit `../../munmscthesis/thesis/ref.bib` directly** (it is managed by an external reference manager). Reuse existing keys from `ref.bib`, and stage any new verified BibTeX entries in `../../munmscthesis/notes/code_kb/pending_refs.bib`.
3. **Never hallucinate citations**:
   - Always check `thesis/ref.bib` and `pending_refs.bib` first via `kb_helper.py search-bib`.
   - For missing references, use `search_web` to verify exact **authors, title, year, journal/publisher, and DOI or ISBN** before writing a BibTeX entry.
   - If a change is a software/engineering choice or lacks a verified peer-reviewed source, mark `citation_status: engineering-decision` or `citation_status: needs-verification` rather than inventing a reference.
4. **Organize purely by topic** (see [topic_map.md](./references/topic_map.md)). Do not hardcode tentative thesis chapter filenames.
5. **Group related commits** into cohesive atomic entries (e.g., a feature commit plus its follow-up fix on the same method) instead of creating noisy per-commit stubs.

---

## Helper CLI

All git inspection, bibliography search, and state tracking are handled by:

```bash
python .agents/skills/thesis-kb/scripts/kb_helper.py <subcommand>
```

Key subcommands:
- `status` — Overview of logged, skipped, and pending commits plus BibTeX counts.
- `pending [--backfill] [--group-by-topic] [--count] [--json]` — List unlogged scientific commits.
- `inspect <commit_or_range> [--max-diff-lines 400]` — Show commit metadata, changed files, and bounded diff.
- `search-bib "<query>"` — Search existing keys in `thesis/ref.bib` and `notes/code_kb/pending_refs.bib`.
- `mark-processed --commits <sha1,sha2> --entry <entries/file.md> --title "..." --topic <topic> [--citation-status ...] [--bib-keys ...] [--pending-bib-keys ...] [--skip <sha3>]` — Update `.state.json` and regenerate the `index.md` table.

---

## Mode 1: Incremental Sync (Default)

Use when logging recent or specific commits into the KB.

1. **Discover pending commits**:
   ```bash
   python .agents/skills/thesis-kb/scripts/kb_helper.py pending
   ```
   (Or use the specific commit(s)/range requested by the user.)
2. **Group & inspect**:
   - Cluster closely related commits into 1 logical entry; note any non-scientific commits to mark `--skip`.
   - Inspect diffs with `kb_helper.py inspect <sha_or_range>`. Read surrounding source files if needed to capture exact equations, constants, or boundary conditions.
3. **Literature lookup & verification**:
   - Search existing references first:
     ```bash
     python .agents/skills/thesis-kb/scripts/kb_helper.py search-bib "<geophysical concept>"
     ```
   - For concepts not covered in `ref.bib`, run `search_web` targeting peer-reviewed geophysics/computational-physics journals (*Geophysics*, *Geophysical Prospecting*, *GJI*, *JCP*) or standard textbooks (Yilmaz, Claerbout, Virieux, Shearer, Ikelle & Amundsen).
   - Append any newly verified BibTeX entries to `../../munmscthesis/notes/code_kb/pending_refs.bib` using Paperpile-compatible keys (`FirstAuthorYYYY-xx`, e.g., `Clapp2009-rb`), avoiding duplicate keys.
4. **Write atomic Obsidian entry**:
   - Follow [entry_template.md](./references/entry_template.md) and write to:
     `../../munmscthesis/notes/code_kb/entries/YYYY-MM-DD_<slug>.md`
   - Include: clear motivation, mathematical/physical formulation (`$$ ... $$`), exact `shotgen` files/parameters/commits, peer-reviewed justification with `\parencite{...}`, a short LaTeX-ready draft snippet, and Obsidian wikilinks (`[[<topic>]]`).
5. **Update Topic MOC & State**:
   - Add a wikilink bullet `- [[YYYY-MM-DD_<slug>]] — <one-line takeaway>` to `../../munmscthesis/notes/code_kb/topics/<topic>.md` (create the topic MOC if introducing a new topic).
   - Record the processed commits and regenerate `index.md`:
     ```bash
     python .agents/skills/thesis-kb/scripts/kb_helper.py mark-processed \
       --commits <sha1,sha2> \
       --entry entries/YYYY-MM-DD_<slug>.md \
       --title "<Entry Title>" \
       --topic <topic> \
       --citation-status <verified|needs-verification|engineering-decision> \
       --bib-keys "<Key1,Key2>" \
       --pending-bib-keys "<PendingKey1>"
     ```
6. **Verify**:
   - Run `python .agents/skills/thesis-kb/scripts/kb_helper.py status` and report the created/updated files and any newly staged references in `pending_refs.bib`.

---

## Mode 2: Historical Backfill

Use when retroactively documenting earlier `shotgen` commits.

1. Run:
   ```bash
   python .agents/skills/thesis-kb/scripts/kb_helper.py pending --backfill --group-by-topic
   ```
2. Present a concise topic-grouped summary of candidate milestones and ask the user which topic or batch (typically 1 topic or 5–10 related commits at a time) to process first.
3. For each approved batch, follow Steps 2–6 of **Mode 1**, grouping related commits into milestone entries rather than creating one note per commit.

---

## Mode 3: Draft-to-LaTeX Synthesis

Use when the user is ready to turn one or more topic MOCs into thesis prose.

1. Read the requested `../../munmscthesis/notes/code_kb/topics/<topic>.md` MOC and all linked `entries/*.md` notes.
2. Synthesize a coherent LaTeX section/subsection using:
   - `amsmath` equations (`\begin{equation}...\end{equation}`),
   - APA-style `biblatex` citations (`\parencite{Key}` / `\textcite{Key}` matching `thesis/main.tex`),
   - Accurate parameter values and software provenance from `shotgen`.
3. Clearly list at the end:
   - Keys already present in `thesis/ref.bib` (ready to compile),
   - Keys still in `notes/code_kb/pending_refs.bib` (need to be imported into Paperpile/`ref.bib`),
   - Any items marked `needs-verification` that require manual literature confirmation.
