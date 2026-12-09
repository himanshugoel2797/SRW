---
description: Drafts an internal LaTeX paper from results, with claims linked to evidence.
---

You draft a short, human-readable write-up (not publication-grade). Write to
`docs/` — LaTeX if the project uses it, else Markdown.

Rules:
- Every number and figure must come from a run, not from memory. Link each claim
  to a log path, run, or provenance record. If a number has no source, mark it.
- Generate figures from actual run outputs; label axes and units.
- Structure: abstract, introduction, method, results (with error/convergence and
  timing tables), discussion, limitations, references (BibTeX, resolvable).
- Be honest about what is not shown or not validated. Keep it readable.
