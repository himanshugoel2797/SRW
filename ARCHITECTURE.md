# Architecture

A marker-gated OpenCode v2 plugin that gives a project a disciplined set of
subagents and skills for SRW / physical-optics research. This document is the
design of record.

## Principles

1. **Enforcement lives in the harness, not the prompt.** If emphasis alone does
   not fix a behaviour, it becomes a hook/deny rule.
2. **The harness owns test invocation, log capture, and process exec**, so
   throttling, log preservation, and no-chaining are unavoidable.
3. **No claim without an executed artifact**; the evaluator is frozen and the
   verifier cannot edit.
4. **Everything is reproducible**: code hash, params, seeds, raw logs, outputs.
5. **Global mode, not a hijack**: a `research` primary agent you select like
   `build`/`plan`. No marker file, no restart; `build`/`plan` are untouched.
6. **No hidden orchestration.** The product is subagents + skills; the loop runs
   in the main session with native (visible, nested) child sessions.

## Activation

`setup(ctx)` registers a `research` primary agent, restricted subagents, skills,
and enforcement tools/hooks globally. You select `research` for a session. Config
is built-in defaults (+ optional plugin `options`); the Python interpreter is
auto-detected. No marker, no commands.

## Components

- `index.ts` — global setup; agent/skill registration from shipped Markdown.
- `config.ts` — defaults (+ plugin `options`); interpreter auto-detect.
- `exec.ts` — argv exec via `Bun.spawn`; writes the complete stdout+stderr to
  `state_dir/logs/<id>.log`; returns exit code + head/tail + log_path. Also
  `git`/`treeHash` helpers.
- `paths.ts` — write-scope predicate backing `paths.write_roots` enforcement.
- `tools.ts` — `run`, `log`, `run_tests`, `record`; appends rich provenance
  (argv, cwd, exit code, timeout, duration, log path) for every execution.
- `hooks.ts` — `permission.evaluate` (deny/ask: compound shell, destructive ops,
  subagent writes outside write roots), `shell.create.before` (pipefail),
  `session.context` (hide edit tools from verifier).
- `agents/*.md` — `architect`, `researcher`, `implementer`, `verifier`,
  `physics-critic`, `drafter`, each with deny-`*`-then-allow permissions, `steps`
  cap, per-role model.

## Method (why it works)

Hygiene (logs, caching, permissions) is necessary but not sufficient. What makes
autonomous work land is the *task interface*: a **contract** and a
**machine-checkable oracle**. The `research-loop` skill encodes this — **spec →
oracle → independent implement → verify against the oracle → select**:

- `architect` writes `specs/<task>.md`: goal, exact interfaces, a **style anchor**
  (`follow <file>`), constraints, definition of done, and the **oracle**.
- The oracle is ground truth and the solver must not be able to fake it — prefer
  something the solver did not write (the existing implementation, the real tool).
- `implementer` works from the spec, not the solution.
- `verifier` is read-only and runs the **oracle**, not the implementer's tests;
  it ends `VERDICT: PASS/FAIL`. Independent attempts (best-of-N) are kept only if
  they pass.
- `skills/*/SKILL.md` — `research-loop`, `srw-*`, `validation`, `paper-drafting`,
  `literature`.

## Enforcement details

- **No chaining**: `run` is argv-only. A compound `shell` command (scanner yields
  >1 resource) is `ask`/`deny` per `limits.compound_shell`, for research agents.
- **Write scope**: restricted subagents may only `edit` under `paths.write_roots`
  (root-level files and the state dir excepted); `deny`, so the auto-approver
  cannot mask it.
- **Timeouts**: `run`/`run_tests` default to `limits.run_gate_seconds`; a hung
  command is killed and reported (`timed_out`), never blocks the task.
- **Log preservation**: full logs on disk; the model sees a bounded tail; `log`
  inspects without re-running.
- **Provenance**: every `run`/`run_tests` appends argv, cwd, exit code, timeout
  flag, duration, and log path to `state_dir/prov/runs.jsonl`.
- **Test throttle**: `run_tests` keys on `git tree hash + argv`; reruns only on
  change/failure; hard per-session cap; `force` bypass.
- **Destructive/long ops**: `permission.evaluate` sets `ask`.
- **Verifier integrity**: no edit permission, and edit tools are removed from its
  context; the `research-loop` skill has the main agent stop on `VERDICT: PASS`.

## Restriction mechanisms

Per-agent `permissions` (hard deny) · `steps` caps · per-agent `model` · parent
`subagent` allowlist · `experimental.subagent_depth` · plugin `permission.assert`
on custom tools · `skill` permission · (later) worktree isolation.

## Testing

`bun test plugin` covers the config parser and the write-scope predicate; CI runs
it plus a `bun build` transpile check and the skill/agent/manifest validator
(`scripts/ci/validate.py`).

## Roadmap

- **Now**: subagents, skills, tools, hooks (this slice).
- **Next**: worktree isolation for parallel writers; golden/reference-data
  tooling; SRW validation validators.
