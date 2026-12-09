# SRW Research Harness

A semi-automated research harness for synchrotron-radiation / physical-optics
modeling (SRW) and for developing SRW itself. It drives any OpenAI-compatible
LLM endpoint, and — crucially — **enforces discipline in the harness, not the
prompt**: tests are throttled and cached, logs are never lost to a pipe, shell
chaining is avoided, subagents are isolated and budgeted, git is auto-initialised,
and "done" is decided by an external oracle.

## Status

Phase **P0 — enforcement core**. See `ARCHITECTURE.md` for the full design.

## Quick start

```bash
# 1. environment (micromamba; Python 3.12)
micromamba create -y -p .env -c conda-forge python=3.12 pip pydantic pydantic-settings httpx rich tomli-w pytest

# 2. configure
cp config.example.toml config.toml   # edit endpoint/model
export OPENAI_API_KEY=...

# 3. use
.env/bin/python -m harness.cli env
.env/bin/python -m harness.cli policy show
.env/bin/python -m harness.cli run "build the srwpy example and run the fast tests"
```

## Layout

```
src/harness/
  config.py       typed settings (pydantic)
  hooks.py        lifecycle hook bus (the enforcement primitive)
  policy.py       built-in policies (no-chaining, path scope, fail-closed)
  exec/           argv runner + guaranteed log capture + log tools
  vcs.py          git auto-init / checkpoint
  env.py          environment manager
  tests_cache.py  content-addressed test throttle
  prov/           provenance records + content-addressed store
  tools/          tool registry + general tools
  llm/            OpenAI-compatible client + agent loop
  cli.py          command line
```
