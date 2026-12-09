# Architecture

A marker-gated OpenCode v2 plugin that turns a project into a disciplined
semi-automated research environment for SRW / physical optics. This document is
the design of record.

## Principles

1. **Enforcement lives in the harness, not the prompt.** If emphasis alone does
   not fix a behaviour, it becomes a hook/deny rule.
2. **The harness owns test invocation, log capture, and process exec**, so
   throttling, log preservation, and no-chaining are unavoidable.
3. **No claim without an executed artifact**; the evaluator is frozen and the
   verifier cannot edit.
4. **Everything is reproducible**: code hash, params, seeds, raw logs, outputs.
5. **Global but inert**: activate only where `research.toml` exists.

## Activation

`setup(ctx)` walks up from `ctx.location.directory` for `research.toml`. Absent →
register nothing. Present → register tools, hooks, commands, restricted subagents,
and skills, all scoped to that project. No global permissions/policies are needed;
scoping rides on per-agent `permissions`.

## Components

- `index.ts` — gated setup; agent/skill registration from shipped Markdown.
- `config.ts` — marker discovery; minimal TOML parse of `research.toml`.
- `exec.ts` — argv exec via `Bun.spawn`; writes the complete stdout+stderr to
  `state_dir/logs/<id>.log`; returns exit code + head/tail + log_path. Also
  `git`/`treeHash` helpers.
- `paths.ts` — write-scope predicate backing `paths.write_roots` enforcement.
- `tools.ts` — `run`, `log`, `run_tests`, `record`; appends rich provenance
  (argv, cwd, exit code, timeout, duration, log path) for every execution.
- `hooks.ts` — `permission.evaluate` (deny/ask: compound shell, destructive ops,
  subagent writes outside write roots), `shell.create.before` (pipefail),
  `session.context` (hide edit tools from verifier).
- `pursue.ts` — `/pursue` (implement→verify loop), `/verify`, `/study`, `/draft`,
  `/lit`.
- `agents/*.md` — `researcher`, `implementer`, `verifier`, `physics-critic`,
  `drafter`, each with deny-`*`-then-allow permissions, `steps` cap, per-role model.
- `skills/*/SKILL.md` — `research-loop`, `srw-build`, `validation`,
  `paper-drafting`, `literature`.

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
  context; a `Stop`-like gate is realised by `/pursue` requiring `VERDICT: PASS`.
  `/pursue` returns immediately and delivers its result asynchronously, so a
  multi-minute loop cannot time out the command request.

## Restriction mechanisms

Per-agent `permissions` (hard deny) · `steps` caps · per-agent `model` · parent
`subagent` allowlist · `experimental.subagent_depth` · plugin `permission.assert`
on custom tools · `skill` permission · (later) worktree isolation.

## Testing

`bun test plugin` covers the config parser and the write-scope predicate; CI runs
it plus a `bun build` transpile check and the skill/agent/manifest validator
(`scripts/ci/validate.py`).

## Roadmap

- **Now**: tools, hooks, subagents, commands, skills (this slice).
- **Next**: worktree isolation for parallel writers; `/pursue` cost accounting;
  golden/reference-data tooling; SRW validation validators.
