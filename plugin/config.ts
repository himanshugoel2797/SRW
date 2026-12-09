// Config for the research mode.
//
// No marker file: the plugin is global and `research` is a primary agent you
// select like `build`/`plan`. Defaults live here; the Python interpreter is
// auto-detected so no per-project file is needed.

import { existsSync } from "node:fs"
import { join } from "node:path"

export interface ResearchConfig {
  root: string
  models: Record<string, string>
  limits: {
    maxTestRunsPerTask: number
    runGateSeconds: number
    compoundShell: "allow" | "ask" | "deny"
    autoApprove: boolean
    subagentSteps: Record<string, number>
  }
  paths: { writeRoots: string[]; stateDir: string }
  env: { python: string }
}

const DEFAULT_WRITE_ROOTS = ["src", "scripts", "runs", "docs", "tests", "notes", "specs"]

const DEFAULT_STEPS: Record<string, number> = {
  architect: 20,
  researcher: 12,
  implementer: 40,
  verifier: 40,
  "physics-critic": 12,
  drafter: 30,
}

/** Prefer a project-local interpreter so `run`/`run_tests` just work. */
function detectPython(root: string, override?: string): string {
  if (override) return override
  for (const p of [".env/bin/python", ".venv/bin/python", "venv/bin/python"]) {
    const abs = join(root, p)
    if (existsSync(abs)) return abs
  }
  return "python3"
}

export function loadConfig(ctx: any): ResearchConfig {
  const root: string = ctx?.location?.directory ?? process.cwd()
  const o: Record<string, any> = ctx?.options ?? {}
  const compound = String(o.compound_shell ?? "ask")
  return {
    root,
    models: o.models ?? {},
    limits: {
      maxTestRunsPerTask: Number(o.max_test_runs_per_task ?? 6),
      runGateSeconds: Number(o.run_gate_seconds ?? 600),
      compoundShell: compound === "allow" || compound === "deny" ? compound : "ask",
      autoApprove: o.auto_approve !== false,
      subagentSteps: { ...DEFAULT_STEPS, ...(o.subagent_steps ?? {}) },
    },
    paths: {
      writeRoots: (o.write_roots as string[]) ?? DEFAULT_WRITE_ROOTS,
      stateDir: String(o.state_dir ?? ".srw-research"),
    },
    env: { python: detectPython(root, o.python) },
  }
}
