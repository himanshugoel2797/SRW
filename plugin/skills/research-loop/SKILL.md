---
name: Research Loop
description: The method — spec + oracle first, independent implementation, verify against the oracle, select. How to produce verifiable results instead of plausible ones.
---

The harness produces **verifiable** results. The model is not the point; the
**contract** and the **oracle** are. Run this loop for every task.

**Start by delegating to the `architect` subagent** to write the spec — do not
implement first. Then `implementer`, then `verifier`.

## 1. Spec first (the contract)

Before any code, write a contract to `specs/<task>.md` — delegate to the
`architect` subagent. It must contain:

- **Goal** — one sentence, the outcome.
- **Contract** — exact interfaces/signatures, files to touch, and a **style
  anchor**: "follow the pattern in `<existing file>`". Faithfulness is part of
  the contract, not a nicety.
- **Constraints** — what must not change (interfaces, behavior, deps).
- **Definition of done** — the exact command whose exit status decides success.
- **Oracle** — the machine-checkable ground truth that decides it.

## 2. The oracle is ground truth

If there is no oracle, build one **before** implementing — you cannot verify
against nothing. Prefer an oracle the solver did **not** write: the existing
implementation, the real tool (e.g. SRW's own `srwl_wfr_cmd`), a compiler, a
reference output. If you must write tests, write them from the spec first and
treat them as **held-out**. The solver must not be able to fake the oracle.

## 3. Implement — independently, from the spec

Delegate to `implementer` with the **spec, not the solution**. It follows the
style anchor and does not invent interfaces. If the task is hard or the first
attempt misses the oracle, run 2–3 **independent** attempts (fresh sessions) and
keep the one that passes — best-of-N. Decompose: one sub-goal per attempt.

## 4. Verify — independent, against the oracle

Delegate to `verifier` (read-only; cannot edit). It derives its own checks from
the spec, runs the **oracle** (not the implementer's tests), tries to falsify
(null-world, edge cases, tamper check), and ends with `VERDICT: PASS` or
`VERDICT: FAIL` plus the oracle command and result. Only PASS is done.

## 5. Select

Keep the attempt that passes the oracle and matches the contract; discard the
rest. Report: the oracle command, its result, and what changed.

## Discipline the harness enforces

- `run` is argv-only; `run_tests` is cached and throttled; full logs are kept;
  provenance is appended.
- The verifier cannot edit; the implementer is confined to `paths.write_roots`.
- State (spec + status) lives in files, not in one context window.
