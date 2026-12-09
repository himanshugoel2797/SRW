# SRW Research Harness

A marker-gated **OpenCode v2 plugin + subagents + skills** for semi-automated
synchrotron-radiation / physical-optics research (SRW) and SRW development.

It enforces, in the harness rather than the prompt, the discipline that models
reliably ignore: tests are throttled and cached, logs are never lost, shell
chaining is avoided, subagents are restricted and budgeted, and "done" is
decided by an independent verifier.

## Design

See [ARCHITECTURE.md](ARCHITECTURE.md). The harness is **global but inert**:
it activates only where a `research.toml` marker exists, so ordinary OpenCode
use is unaffected.

## Install

```sh
# plugin is referenced from the global config (already wired):
#   ~/.config/opencode/opencode.json -> "plugins": ["/path/to/plugin"]
# then, in any research project, drop a marker:
cp /path/to/plugin/../research.toml ./research.toml
```

## Use

```
/pursue <goal>     # loop implementer→verifier until verified
/study <topic>     # researcher → implementer → verifier
/verify [aspect]   # independent verification
/lit <topic>       # literature survey
/draft             # internal LaTeX draft from results
```

Subagents: `researcher`, `implementer`, `verifier`, `physics-critic`, `drafter`.

## Layout

```
plugin/
  index.ts        gated setup; registers tools/hooks/commands/agents/skills
  config.ts       marker discovery + research.toml parsing
  exec.ts         argv exec with full-log capture; git/tree-hash helpers
  tools.ts        run, log, run_tests (cached), record
  hooks.ts        permission/tool/shell hooks (the enforcement)
  pursue.ts       /pursue loop and helper commands
  agents/*.md     restricted subagents
  skills/*/SKILL.md
research.toml     marker + config
```

## License

MIT — see [LICENSE](LICENSE).

`plugin/skills/srw-analysis` and `plugin/skills/run-diff` are adapted from the
MIT-licensed [diffman](https://github.com/himanshugoel2797/diffman) project.

