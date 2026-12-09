// Enforcement hooks. Everything the model cannot self-apply lives here.

import { appendFileSync, mkdirSync } from "node:fs"
import { dirname } from "node:path"

import type { ResearchConfig } from "./config"
import { statePaths } from "./tools"

export const RESEARCH_AGENTS = new Set([
  "researcher",
  "implementer",
  "verifier",
  "physics-critic",
  "drafter",
])

const DESTRUCTIVE = [
  /\brm\s+-[a-z]*r/i,
  /\bgit\s+push\b/,
  /\b(pip|pip3)\s+install\b/,
  /\bapt(-get)?\s+install\b/,
  /\bgit\s+reset\b/,
]

export function registerHooks(ctx: any, cfg: ResearchConfig) {
  const { provPath } = statePaths(cfg)

  // Deny/ask path. Runs for allow/ask decisions (an explicit deny is final).
  ctx.permission.hook("evaluate", (event: any) => {
    const agent = event.agent
    if (!agent || !RESEARCH_AGENTS.has(agent)) return
    const resources: string[] = event.resources ?? []
    const cmd = resources.join(" ")

    if (event.action === "shell") {
      if (resources.length > 1 && cfg.limits.compoundShell !== "allow") {
        event.effect = cfg.limits.compoundShell
        event.message = `compound shell (${resources.length} commands): prefer run(argv), or split`
        return
      }
    }
    if (event.action === "shell" || event.action === "run" || event.action === "run_tests") {
      if (DESTRUCTIVE.some((r) => r.test(cmd))) {
        event.effect = "ask"
        event.message = "destructive command — confirm"
      }
    }
  })

  // Real exit codes even with pipes (research projects only).
  ctx.shell.hook("create.before", (event: any) => {
    if (/bash|zsh/.test(event.shell ?? "") && !event.command.startsWith("set -o pipefail")) {
      event.command = "set -o pipefail; " + event.command
    }
  })

  // Keep verifier honest: hide edit tools from it.
  ctx.session.hook("context", (event: any) => {
    if (event.agent === "verifier" && event.tools) {
      delete event.tools.write
      delete event.tools.edit
      delete event.tools.patch
    }
  })

  // Auto-provenance for executed commands.
  ctx.tool.hook("execute.after", (event: any) => {
    if (!["run", "run_tests"].includes(event.tool)) return
    const rec = {
      ts: new Date().toISOString(),
      kind: event.tool,
      agent: event.agent ?? "",
      session: event.sessionID ?? "",
      status: event.status,
    }
    try {
      mkdirSync(dirname(provPath), { recursive: true })
      appendFileSync(provPath, JSON.stringify(rec) + "\n")
    } catch {}
  })
}
