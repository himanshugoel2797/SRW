---
name: Research Loop
description: The general research process — pin the scope, ground the problem in a fixture and a trusted reference, implement independently, verify against real numbers, select. Domain-agnostic.
---

Results are **verifiable** or they are worthless. The model is not the point; the
**fixture**, the **trusted reference**, and the **oracle** are. This is the process
for *any* task — the concrete domain only fills in the blanks.

**Start by delegating to the `architect`** to write the spec — do not implement
first. Then `implementer`, `oracle`, `verifier`.

## 0. Pin the scope — ask, don't assume

Open-ended tasks ("improve X") are under-specified. Ask the user 2–4 concrete
questions (`question` tool) before speccing: what kind of improvement? what must
not change? what is the success criterion, and on what fixture? If you cannot ask,
state the assumption. Do not silently invent scope.

For an open-ended improvement, enumerate 2–3 candidate approaches and justify the
pick before speccing.

## 1. Spec first (the contract)

`specs/<task>.md`, via the `architect`, must contain: **Goal**; **Contract**
(interfaces, files, a **style anchor** — "follow `<existing file>`");
**Constraints**; **Definition of done**; **Fixture** (the concrete inputs);
**Reference** (the trusted ground truth, not written by the solver);
**Properties**; **Tolerances**.

## 2. How to tell if something is correct

Correctness is **not** resemblance. It is: run the **trusted reference** and the
candidate on the **identical fixture** and compare the quantities the reference
produces, within a stated tolerance. Then check the properties that are not
"matches the reference" (a cost bound, an error estimate, an invariance) on the
same fixture. Make every check **discriminating** — it must fail on a plausible
wrong solution. If there is no trusted reference, build one before implementing.

## 3. Implement — independently, from the spec

Delegate to `implementer` with the **spec, not the solution**. It follows the style
anchor and does not invent interfaces. Hard task or first attempt misses → 2–3
**independent** attempts; keep the one that passes (best-of-N).

## 4. Oracle — grounded numbers

Delegate to `oracle` (independent; writes only verification scripts). It builds the
fixture + reference + comparison + property checks and reports `ORACLE: PASS/FAIL`
with commands and numbers.

## 5. Verify — independent judgement

Delegate to `verifier` (read-only). It judges whether the oracle is *sound*
(grounded, discriminating), null-world and tamper checks, re-runs, ends
`VERDICT: PASS/FAIL`. Only PASS is done.

## 6. Select

Keep the attempt that passes; report the commands and the numbers.

## Two general rules

- **Do not leak the method.** For an independent replication, give the *problem*,
  not the method: naming the cost, the free parameter, or the scheme hands over the
  answer.
- **Use the existing machinery / examples**, not a hand-rolled re-implementation.

## Discipline the harness enforces

- `run` is argv-only; `run_tests` is cached; full logs are kept; provenance is
  appended.
- The verifier cannot edit; subagents are confined to `paths.write_roots`.
- State (spec + status) lives in files, not in one context window.
