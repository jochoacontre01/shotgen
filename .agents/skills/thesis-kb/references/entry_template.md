# Atomic KB Entry Template

Save each atomic entry to:
`../../munmscthesis/notes/code_kb/entries/YYYY-MM-DD_<slug>.md`

```markdown
---
id: YYYY-MM-DD_<slug>
date: YYYY-MM-DD
commits: [<short_sha>]
branch: <branch_name>
topic: <topic_moc_name>
status: draft
citation_status: verified   # verified | needs-verification | engineering-decision
bib_keys: []                # keys already in thesis/ref.bib
pending_bib_keys: []        # keys staged in notes/code_kb/pending_refs.bib
tags: [shotgen, <domain_tags>]
---

# <Clear Methodological Title>

## Summary & Motivation
Concise explanation of the geophysical, numerical, or computational problem encountered and why this change was implemented.

## Physical / Mathematical Formulation
Key equations (`$$ ... $$`), stability/dispersion criteria, discretization formulas, or algorithmic steps.

## Implementation in `shotgen`
- **Files**: `<path/to/file.py>`
- **Key Parameters / Defaults**: ...
- **Commits**: `<short_sha>` (`<commit subject>`)

## Peer-Reviewed Justification
- **Existing `ref.bib`**:
  - `\parencite{Key}` — How this article or textbook supports the method/assumption.
- **Pending (`pending_refs.bib`)**:
  - `\parencite{PendingKey}` — DOI/ISBN and exact relevance (ready to import into Paperpile/Zotero).

## Draft-Ready LaTeX Snippet
```latex
% Ready to adapt into thesis LaTeX prose
... \parencite{Key} ...
```

## Related Notes
- [[<topic_moc_name>]]
```
