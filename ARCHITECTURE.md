# Architecture

Semi-automated research harness for SRW (Synchrotron Radiation Workshop) and
physical-optics modeling. This document is the design of record; it is revised as
the plan evolves.

## North star

Run the whole research loop under harness-enforced discipline:

> survey literature → connect a method to a physics problem → implement in the SRW
> stack → validate to expert standards → run studies → draft a human-readable
> internal paper

…while never letting the LLM be its own judge. Both **code development** and
**simulation studies** are first-class.

## Principles (evidence-backed)

1. **Enforcement lives in the harness, not the prompt.** If emphasis alone does
   not fix a behaviour, it becomes a hook/deny rule. Keep the enforced set small.
2. **Deterministic vs non-deterministic.** Prompts are advisory; hooks, deny
   rules, budgets and sandboxes are executed by the harness every time.
3. **No claim without an executed artifact.** Reading-only review catches ~2% of
   issues; running catches ~97%.
4. **External oracle decides "done".** Deterministic checks first, then a
   null-world check, then tamper detection, then a fresh read-only verifier.
5. **The evaluator is frozen** and the success criterion is preregistered before
   the run.
6. **Everything is a reproducible artifact**: code hash, env fingerprint, params,
   seeds, raw logs, outputs, and the reasoning trace.
7. **Cheap first**: dry-run and coarse grids before expensive production runs.

## Non-goals

A provenance database (AiiDA/FireWorks), a workflow DSL, RDF in the hot loop, a
custom hook/config engine, a "control-plane/execution-plane" abstraction.

## Scope decision

**SRW-first monolith.** A single codebase with SRW concepts present throughout,
with clean internal seams so a domain-pack split can come later. The LLM is a
remote OpenAI-compatible endpoint; its location is irrelevant.

## Control flow

```
task ──▶ agent loop ──▶ tool call ──▶ PreToolUse hooks ──▶ dispatch ──▶ PostToolUse
             ▲                              │ deny/transform
             └──────── tool result ◀────────┘
                                   │
                        Stop hook: verifier must pass
```

## Enforcement model

The hook bus (`hooks.py`) mirrors the proven lifecycle model. Decisions:
`allow | deny | transform(updatedInput) | ask`. A crashed/timed-out hook is
**fail-closed** when `policy.fail_closed` is set. Precedence: `deny > ask > allow`.

Built-in policies (`policy.py`):

- **no_chaining** — a `run` call that passes a shell string containing
  `&& || ; | > < &` is rejected with a hint to pass argv, or auto-rewritten
  (`cd x && cmd` → `cwd=x`). The harness always execs argv, never a pipe.
- **path_scope** — writes outside `write_roots` are denied/asked.
- **fail_closed** — security-relevant hooks block on crash.

### Runner & logs (`exec/`)

`runner.run(argv, ...)` execs a single program via `execve` semantics, writing
the *complete* stdout+stderr to `runs/<id>/logs/<name>.log` and returning only a
bounded **head+tail** preview plus the exit code and log path. The model never
sees a truncated pipe. `shell.run_shell()` is the explicit escape hatch and
always uses `bash -o pipefail -c`. `logs.read_log(path, grep=, tail=, head=)`
inspects without re-running.

### Tests (`tests_cache.py`)

The **only** way to run tests. A content-addressed cache keys on
`git tree hash + argv + env allowlist + toolchain id`. Rules: always rerun after
a failure; always rerun when inputs changed; hard per-task cap; cooldown. A
full run is forced on config/data changes and at merge boundaries.

### Subagents (P1)

Worktree-isolated, tool-allowlisted, budgeted, returning a schema-validated
summary. One branch per worktree. Worktrees isolate files — not ports/caches.

### Git (`vcs.py`)

Projects are auto-initialised with `.gitignore`; the agent checkpoints at
meaningful boundaries; destructive operations require a clean/committed tree.

## Provenance (`prov/`)

Canonical append-only JSONL (`runs.jsonl`) plus a per-run JSON, defined with
pydantic and mapped onto W3C PROV (Activity/Entity/Agent). A `repro_key`
hash of `tree_hash + env_hash + config_hash + inputs` enables dedup and
"did we already run this exactly?". Large artifacts go to a content-addressed
store (`prov/store.py`, sha256, verify-on-read).

## Validation (P2)

A `Validator` declares `setup / run / assert / tolerance / reference`. Generic
kinds: reference-comparison, convergence, invariants, determinism/seed-variance,
device/precision parity, timing. SRW-specific validators (analytic anchors) are
added in the SRW layer.

## Paper (P3)

Section model + figures generated from runs + **claim→evidence binding** so every
number comes from provenance, not the model's memory + BibTeX + compile.

## Roadmap

- **P0 — enforcement core** (this phase): config, hooks, runner+logs, vcs, env,
  tests cache, provenance+CAS, trace, CLI, self-eval.
- **P1** worktree subagents, `pursue` goal loop, verifier chain.
- **P2** SRW build adapter (cpu/omp/cuda), validation framework.
- **P3** research + paper frameworks, memory.
- **P4** SRW simulation adapters, sweeps/optimization.

## Decision log

| Decision | Choice |
|---|---|
| Defaults auto-relax? | No — explicit only |
| Verifier | deterministic-first, LLM fallback |
| Golden data | external store, manifest + sha256 |
| SRW build | CUDA from start; cpu/omp/cuda dirs |
| Role models | per-role overrides |
| P0 scope | enforcement core only |
| Architecture | SRW-first monolith |
| Python | pinned 3.12 (micromamba) |
