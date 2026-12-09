---
name: Research Config
description: How to configure the research harness (plugin options) — models, python, limits, write_roots.
---

The harness needs **no per-project file**. It is global, and `research` is a
primary agent you select like `build`/`plan`. Configuration is optional and lives
in `~/.config/opencode/opencode.jsonc` under the plugin's `options`.

```jsonc
{
  "plugins": [
    { "package": "/path/to/srw-harness/plugin",
      "options": {
        "python": ".env/bin/python",          // else auto-detected, else python3
        "models": { "verifier": "provider/strong-model" },
        "write_roots": ["src", "scripts", "runs", "docs", "tests", "notes", "specs"],
        "state_dir": ".srw-research",
        "max_test_runs_per_task": 6,
        "run_gate_seconds": 600,
        "compound_shell": "ask",
        "auto_approve": true
      } }
  ]
}
```

## What each option does

- `python` — interpreter for `run`/`run_tests`. Auto-detected from
  `.env/bin/python`, `.venv/bin/python`, `venv/bin/python`, else `python3`.
- `models` — per-role `provider/model` (e.g. a strong `verifier`). Empty inherits
  the session model.
- `write_roots` — directories a subagent may edit (root-level files are always
  allowed). Defaults to the standard project dirs + `specs`.
- `state_dir` — logs, cache, provenance (git-ignored).
- `run_gate_seconds` — default `run`/`run_tests` timeout.
- `compound_shell` — `allow` | `ask` | `deny` for `a && b`, `a | b`.
- `auto_approve` — auto-approve asks in non-interactive subagent sessions.

## Notes

- Options are read when the plugin loads (restart to pick up changes).
- Nothing is required: with no options the defaults above apply and the harness
  just works.
