# SRW Research Harness

> A **marker-gated OpenCode v2 plugin** that gives a project a disciplined set of
> **subagents and skills** for synchrotron-radiation / physical-optics research
> (SRW) and for developing SRW itself.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![OpenCode v2](https://img.shields.io/badge/opencode-v2-blue)
[![ci](https://github.com/himanshugoel2797/srw-harness/actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

## Why

LLM agents ignore discipline that is only written in a prompt. This harness puts
the discipline **in the harness** — the parts you cannot rely on the model to
apply:

- **Tests are throttled and cached** (content-addressed) — no wasteful re-runs.
- **Logs are never lost** — full stdout/stderr to disk; the model sees a bounded tail.
- **No shell chaining by default** — one program per call, real exit codes.
- **Subagents are restricted and budgeted**, and a **read-only verifier** that
  cannot tamper decides "done".
- **Auto git checkpoints** and **provenance records** for every run (command,
  cwd, exit code, duration, log path).
- **Everything is reproducible**: code hash, params, logs, outputs.

## How it works

The plugin is installed **globally** but **inert** unless a `research.toml`
marker exists in the project. Outside a research project only the
`research-config` skill and the `/init` command load; with the marker present the
subagents, skills, and enforcement tools/hooks register, scoped to that project.
The built-in `build` agent and ordinary OpenCode use are unaffected.

There are **no orchestration commands**. You drive with the main agent; it calls
the subagents via the `subagent` tool, and skills load as context. The
implement→verify loop is just the `research-loop` skill.

## Requirements

- **OpenCode v2** (v2.3+). Not compatible with V1.
- For SRW work: a Python 3.12 environment with `srwpy` and `pytest`, pointed at
  by `env.python` in `research.toml`.

## Install

```sh
# 1. make the plugin available to OpenCode (globally)
opencode plugin add /path/to/srw-harness/plugin
#   …or add "/path/to/srw-harness/plugin" to `plugins` in ~/.config/opencode/opencode.jsonc

# 2. in each research project, drop the marker
cp /path/to/srw-harness/research.toml ./research.toml
#   …or run  /init  from OpenCode

# 3. edit research.toml (models, paths, limits)
```

## Using it

The harness produces **verifiable** results, not plausible ones. The method
(`research-loop` skill) is: **spec + oracle first**, then independent
implementation, then verification **against the oracle**, then select.

- Ask the main agent to **use the `architect` subagent** to write the contract
  (`specs/<task>.md`: goal, interfaces, style anchor, constraints, definition of
  done, and the oracle). No oracle → build one first.
- **`implementer`** works from the spec, following the named existing pattern.
- **`verifier`** (read-only) runs the **oracle** — the machine-checkable ground
  truth — not the implementer's tests — and ends with `VERDICT: PASS/FAIL`.
- Run 2–3 independent attempts and keep the one that passes (best-of-N).

Subagents run as visible, nested child sessions and report back.

## Subagents

Each has deny-`*`-then-allow permissions, a `steps` cap, and a per-role model.

| Agent | Writes | Purpose |
|---|---|---|
| `architect` | specs | writes the contract (spec + oracle + decomposition) |
| `researcher` | no | literature/web, cited summary |
| `implementer` | yes | implements the spec faithfully, proves it |
| `verifier` | no | independent, read-only, verifies against the oracle |
| `physics-critic` | no | adversarial falsification |
| `drafter` | docs | internal LaTeX draft |

## Skills

`research-loop`, `validation`, `paper-drafting`, `literature`, `research-config`,
`skill-maintenance`, and SRW guides `srw-api`, `srw-scripting`, `srw-conventions`,
`srw-build`, `srw-propagation`, `srw-tuning`, `srw-analysis`, `run-diff`.
(Only `research-config` loads outside a research project.)

## Enforcement

**Tools**: `run` (argv + full log), `log` (grep/tail a captured log), `run_tests`
(throttled + cached), `record` (provenance).

**Hooks**: compound `shell` → ask/deny; destructive ops → ask; subagent writes
outside `paths.write_roots` → deny; `pipefail` injection; edit tools hidden from
the verifier. A `permission.asked` auto-approver keeps non-interactive subagents
unblocked (`limits.auto_approve`). `run`/`run_tests` are capped by
`limits.run_gate_seconds` (override with `timeout_s`), so a hung command cannot
hang the task.

## Configuration (`research.toml`)

```toml
[models]                # providerID/model per role; "" inherits the session model
main = ""
verifier = ""           # a strong model here is worth it

[limits]
max_test_runs_per_task = 6
run_gate_seconds = 600     # default run/run_tests timeout; a hung command is killed
compound_shell = "ask"     # allow | ask | deny
auto_approve = true        # auto-approve asks in non-interactive subagents

[limits.subagent_steps]    # per-subagent step cap
implementer = 40
verifier = 40

[paths]
write_roots = ["src", "scripts", "runs", "docs", "tests", "notes"]
state_dir = ".srw-research"   # logs, cache, provenance

[env]
python = ".env/bin/python"
```

## Provenance & logs

Every `run`/`run_tests` appends a record to `.srw-research/prov/runs.jsonl`
(command, cwd, exit code, timeout flag, duration, log path) and writes a full log
under `.srw-research/logs/`. The test cache lives in `.srw-research/cache.json`.
All of it is git-ignored.

Subagents may only edit under `paths.write_roots` (plus root-level files); other
top-level directories are denied so a task cannot scatter files. The main agent
is unconstrained.

## SRW skills & maintenance

The `srw-*` skills are **generated from the SRW source at a pinned ref** (see
`plugin/skills/_sources.json`), with `file:line` citations; `skill-maintenance`
documents how to re-derive them. `srw-analysis` and `run-diff` are adapted from
the MIT-licensed [diffman](https://github.com/himanshugoel2797/diffman).

## Repository layout

```
plugin/
  index.ts        gated setup; registers subagents + skills + tools/hooks
  config.ts       marker discovery + research.toml parsing
  exec.ts         argv exec with full-log capture; git/tree-hash helpers
  paths.ts        write-scope predicate (write_roots enforcement)
  tools.ts        run, log, run_tests (cached), record
  hooks.ts        permission/tool/shell hooks (the enforcement)
  permissions.ts  auto-approver for non-interactive sessions
  *.test.ts       bun tests for config parsing and the write-scope predicate
  agents/*.md     restricted subagents
  skills/*/SKILL.md
research.toml     marker + config
docs/design-notes.md   background research behind the design
scripts/ci/validate.py CI validator
```

## Extending

Add a skill by creating `plugin/skills/<id>/SKILL.md` (frontmatter `name` +
`description`); it registers automatically. Add a subagent with
`plugin/agents/<id>.md` and an entry in `ALLOW` in `index.ts`. Run the harness's
own tests with `bun test plugin`.

## License

MIT — see [LICENSE](LICENSE).
