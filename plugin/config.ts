// Config for the research mode.
//
// No marker file: the plugin is global and `research` is a primary agent you
// select like `build`/`plan`. Defaults live here and are domain-agnostic; the
// interpreter/test command are auto-detected so no per-project file is needed.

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
    requireSpec: boolean
    requireVerdict: boolean
    subagentSteps: Record<string, number>
  }
  paths: { writeRoots: string[]; roleWriteRoots: Record<string, string[]>; stateDir: string }
  env: { python: string; test: string[] }
}

// Empty = no assumed directory layout: any path inside the project root is
// writable. Non-empty = restrict in-root writes to these top-level names, and
// allow absolute external trees.
const DEFAULT_WRITE_ROOTS: string[] = []

const DEFAULT_STEPS: Record<string, number> = {
  architect: 20,
  oracle: 40,
  researcher: 12,
  implementer: 40,
  verifier: 40,
  "physics-critic": 12,
  drafter: 30,
}

/** Prefer a project-local interpreter so `run`/`run_tests` just work. */
function detectPython(root: string, override?: string): string {
  if (override) return override
  const venv = process.env.VIRTUAL_ENV
  const rels = [
    ".env/bin/python",
    ".venv/bin/python",
    "venv/bin/python",
    ".env/Scripts/python.exe",
    ".venv/Scripts/python.exe",
    "venv/Scripts/python.exe",
  ]
  if (venv) for (const r of ["bin/python", "Scripts/python.exe"]) {
    const abs = join(venv, r)
    if (existsSync(abs)) return abs
  }
  for (const p of rels) {
    const abs = join(root, p)
    if (existsSync(abs)) return abs
  }
  return "python3"
}

/** The project's test command, so `run_tests` is not pytest-only. */
function detectTest(root: string, python: string, override?: string[]): string[] {
  if (override && override.length) return override
  const has = (f: string) => existsSync(join(root, f))
  if (has("Cargo.toml")) return ["cargo", "test", "--quiet"]
  if (has("go.mod")) return ["go", "test", "./..."]
  if (has("package.json")) return ["npm", "test", "--silent", "--"]
  if (
    has("pyproject.toml") ||
    has("setup.py") ||
    has("setup.cfg") ||
    has("pytest.ini") ||
    has("tox.ini")
  )
    return [python, "-m", "pytest", "-q"]
  if (has("Makefile")) return ["make", "test"]
  return [python, "-m", "pytest", "-q"]
}

export function loadConfig(ctx: any): ResearchConfig {
  const root: string = ctx?.location?.directory ?? process.cwd()
  const o: Record<string, any> = ctx?.options ?? {}
  const compound = String(o.compound_shell ?? "ask")
  const python = detectPython(root, o.python)
  return {
    root,
    models: o.models ?? {},
    limits: {
      maxTestRunsPerTask: Number(o.max_test_runs_per_task ?? 6),
      runGateSeconds: Number(o.run_gate_seconds ?? 600),
      compoundShell: compound === "allow" || compound === "deny" ? compound : "ask",
      autoApprove: o.auto_approve !== false,
      requireSpec: o.require_spec !== false,
      requireVerdict: o.require_verdict !== false,
      subagentSteps: { ...DEFAULT_STEPS, ...(o.subagent_steps ?? {}) },
    },
    paths: {
      writeRoots: (o.write_roots as string[]) ?? DEFAULT_WRITE_ROOTS,
      roleWriteRoots: (o.role_write_roots as Record<string, string[]>) ?? {},
      stateDir: String(o.state_dir ?? ".research"),
    },
    env: { python, test: detectTest(root, python, o.test_command as string[]) },
  }
}
