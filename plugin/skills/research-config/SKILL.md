---
name: Research Config
description: Interactively create or edit research.toml, the marker + config that activates the harness.
---

`research.toml` both **marks** a directory as a research project (the plugin is
inert without it) and configures the harness. Build it by interviewing the user,
then write the file at the project root.

## Steps

1. Confirm the project root (where the marker should live).
2. If it does not exist yet, `/init` scaffolds a default; otherwise edit the
   existing file. (Skills and `/init` are always available, so this works even
   before the harness is active.)
3. Ask about, and fill, each section below. Offer the defaults and say what each
   does. Keep it minimal unless the user wants more.
4. Write `research.toml`, then run `run { command: "cat", args: ["research.toml"] }`
   so the user sees it, and mention that saving triggers a reload.

## Sections

```toml
[models]
# providerID/model per role; "" inherits the session model.
main = ""
researcher = ""        # cheap model is fine for recon
verifier = ""          # a strong model is worth it here
"physics-critic" = ""
drafter = ""

[limits]
max_test_runs_per_task = 6     # hard cap on run_tests per session
run_gate_seconds = 600         # default run/run_tests timeout (kills a hung command)
compound_shell = "ask"         # allow | ask | deny  (a && b, a | b)
auto_approve = true            # auto-approve asks in non-interactive subagents

[limits.subagent_steps]
researcher = 12
implementer = 40
verifier = 40
"physics-critic" = 12
drafter = 30

[paths]
write_roots = ["src", "scripts", "runs", "docs", "tests", "notes"]
state_dir = ".srw-research"    # logs, cache, provenance

[env]
python = ".env/bin/python"     # interpreter used by run/run_tests
```

## Guidance to give the user

- `compound_shell = "ask"` is a good default; `"deny"` is stricter, `"allow"`
  loosest.
- Set `verifier` to a strong model and `researcher` to a cheap one if cost matters.
- Keep `write_roots` tight; they bound where agents may edit.
- `env.python` should point at the interpreter with `srwpy`/`pytest` installed.
- Adding this file to an existing project activates the whole harness; removing
  it deactivates it.

## Validate

- Ensure it parses: the plugin reads it on activation; a broken file means the
  harness stays inert.
- Check no secrets are inlined; use the project env for those.
