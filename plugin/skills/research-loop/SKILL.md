---
name: Research Loop
description: How to run a research task end-to-end with the harness subagents and enforced discipline.
---

## Loop

Drive this in the main session, delegating to subagents (they run as visible,
nested child sessions and report back):

1. **Scout** — `researcher` for prior art and method connections; `physics-critic`
   to falsify the plan.
2. **Implement** — `implementer` makes the smallest change and proves it.
3. **Verify** — `verifier` independently checks (read-only; cannot tamper). It
   ends with `VERDICT: PASS` or `VERDICT: FAIL`.
4. On FAIL, feed the findings into the next `implementer` round; repeat until PASS.
5. **Draft** — `drafter` writes an internal paper with claims linked to evidence.

Checkpoint to git after each round.

## Discipline the harness enforces

- `run` is argv-only; no `&&`/`|` (a compound `shell` command asks first).
- `run_tests` is cached by input hash and throttled — it refuses unchanged re-runs.
- `run`/`run_tests` are time-capped (`limits.run_gate_seconds`); a hung command is killed.
- Logs are always kept in full; inspect with `log`, don't re-run.
- Provenance (argv, exit code, duration, log path) is appended for `run`/`run_tests`.
- Subagent edits are confined to `paths.write_roots`; a write elsewhere is denied.

## Rules of thumb

- Prefer many independent attempts over one long run.
- Freeze the success criterion before running.
- No claim without an executed artifact.
