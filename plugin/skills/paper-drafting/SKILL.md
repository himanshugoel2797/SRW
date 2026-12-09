---
name: Paper Drafting
description: What an internal write-up must contain, and how to keep claims honest — domain-agnostic.
---

Internal drafts are for humans to read, not for submission. Still, every claim
must trace to evidence.

Minimum artifact set:
- Equations: the model, the algorithm, error/metric definitions.
- Figures generated from runs: mode intensity **and** phase, coherence decay
  μ(Δx)/μ(Δy), error-vs-rank, eigenvalue spectrum (log), convergence, timing.
- Tables: error vs reference, runtime and peak memory vs baseline, hardware.
- A one-command repro entrypoint and pinned environment.

Honesty rules:
- Every number links to a run/log; mark any that does not.
- Report the selection rule when many attempts were made (avoid cherry-picking).
- Separate "it runs" from "it is numerically correct".
- State limitations and what was not validated.

Compile the draft if needed (e.g. `latexmk`) via `run`.
