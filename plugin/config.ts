// Marker + config loading. The harness activates only where `research.toml` exists.

import { existsSync, readFileSync } from "node:fs"
import { dirname, join, resolve } from "node:path"

export const MARKER = "research.toml"

export const DEFAULT_RESEARCH_TOML = `# Presence of this file marks a research project and configures the harness.
# The plugin is global but stays inert in any directory without this marker.

[models]
# providerID/model per role. Empty inherits the session model.
main = ""
researcher = ""
verifier = ""
"physics-critic" = ""
drafter = ""

[limits]
max_test_runs_per_task = 6
run_gate_seconds = 600
compound_shell = "ask"
auto_approve = true
max_pursue_iters = 4
pursue_budget_seconds = 3600

[limits.subagent_steps]
researcher = 12
implementer = 40
verifier = 40
"physics-critic" = 12
drafter = 30

[paths]
write_roots = ["src", "scripts", "runs", "docs", "tests", "notes", "plugin"]
state_dir = ".srw-research"

[env]
python = "python3"
`

export interface ResearchConfig {
  root: string
  models: Record<string, string>
  limits: {
    maxTestRunsPerTask: number
    runGateSeconds: number
    compoundShell: "allow" | "ask" | "deny"
    autoApprove: boolean
    maxPursueIters: number
    pursueBudgetSeconds: number
    subagentSteps: Record<string, number>
  }
  paths: { writeRoots: string[]; stateDir: string }
  env: { python: string }
}

export function findMarker(start: string): string | null {
  let dir = resolve(start)
  for (;;) {
    if (existsSync(join(dir, MARKER))) return join(dir, MARKER)
    const parent = dirname(dir)
    if (parent === dir) return null
    dir = parent
  }
}

function stripComment(line: string): string {
  let inStr = false
  let quote = ""
  for (let i = 0; i < line.length; i++) {
    const c = line[i]
    if (inStr) {
      if (c === quote) inStr = false
      continue
    }
    if (c === '"' || c === "'") {
      inStr = true
      quote = c
      continue
    }
    if (c === "#") return line.slice(0, i)
  }
  return line
}

function splitTop(s: string): string[] {
  const out: string[] = []
  let depth = 0
  let inStr = false
  let quote = ""
  let cur = ""
  for (const c of s) {
    if (inStr) {
      cur += c
      if (c === quote) inStr = false
      continue
    }
    if (c === '"' || c === "'") {
      inStr = true
      quote = c
      cur += c
      continue
    }
    if (c === "[" || c === "{") depth++
    if (c === "]" || c === "}") depth--
    if (c === "," && depth === 0) {
      out.push(cur)
      cur = ""
      continue
    }
    cur += c
  }
  if (cur.trim()) out.push(cur)
  return out
}

function unquote(s: string): string {
  const t = s.trim()
  if ((t.startsWith('"') && t.endsWith('"')) || (t.startsWith("'") && t.endsWith("'"))) return t.slice(1, -1)
  return t
}

function parseValue(raw: string): unknown {
  const s = raw.trim()
  if (s.startsWith("[") && s.endsWith("]")) {
    const inner = s.slice(1, -1).trim()
    return inner ? splitTop(inner).map(parseValue) : []
  }
  if (s.startsWith("{") && s.endsWith("}")) {
    const obj: Record<string, unknown> = {}
    for (const part of splitTop(s.slice(1, -1).trim())) {
      const eq = part.indexOf("=")
      if (eq < 0) continue
      obj[unquote(part.slice(0, eq))] = parseValue(part.slice(eq + 1))
    }
    return obj
  }
  if (s === "true") return true
  if (s === "false") return false
  const n = Number(s)
  if (s !== "" && !Number.isNaN(n)) return n
  return unquote(s)
}

function parseToml(text: string): Record<string, any> {
  const root: Record<string, any> = {}
  let cur: Record<string, any> = root
  for (const raw of text.split(/\r?\n/)) {
    const line = stripComment(raw).trim()
    if (!line) continue
    const sec = line.match(/^\[([^\]]+)\]$/)
    if (sec) {
      cur = root
      for (const part of sec[1].split(".")) {
        const key = unquote(part)
        cur[key] = cur[key] ?? {}
        cur = cur[key]
      }
      continue
    }
    const eq = line.indexOf("=")
    if (eq < 0) continue
    cur[unquote(line.slice(0, eq))] = parseValue(line.slice(eq + 1))
  }
  return root
}

const DEFAULT_STEPS: Record<string, number> = {
  researcher: 12,
  implementer: 40,
  verifier: 40,
  "physics-critic": 12,
  drafter: 30,
}

export function loadConfig(markerPath: string): ResearchConfig {
  const root = dirname(markerPath)
  const raw = parseToml(readFileSync(markerPath, "utf8"))
  const limits = raw.limits ?? {}
  const paths = raw.paths ?? {}
  const env = raw.env ?? {}
  const compound = String(limits.compound_shell ?? "ask")
  return {
    root,
    models: raw.models ?? {},
    limits: {
      maxTestRunsPerTask: Number(limits.max_test_runs_per_task ?? 6),
      runGateSeconds: Number(limits.run_gate_seconds ?? 600),
      compoundShell: compound === "allow" || compound === "deny" ? compound : "ask",
      autoApprove: limits.auto_approve !== false,
      maxPursueIters: Number(limits.max_pursue_iters ?? 4),
      pursueBudgetSeconds: Number(limits.pursue_budget_seconds ?? 3600),
      subagentSteps: { ...DEFAULT_STEPS, ...(limits.subagent_steps ?? {}) },
    },
    paths: {
      writeRoots: (paths.write_roots as string[]) ?? ["src", "scripts", "runs", "docs", "tests", "notes", "plugin"],
      stateDir: String(paths.state_dir ?? ".srw-research"),
    },
    env: { python: String(env.python ?? "python3") },
  }
}
