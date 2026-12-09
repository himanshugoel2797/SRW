// Research harness plugin — global but inert without a `research.toml` marker.
//
// When a marker is found, it registers tools, hooks, commands, restricted
// subagents, and skills, all scoped to this project. Without the marker it
// registers nothing, so ordinary OpenCode use is unaffected.

import { existsSync, readFileSync, readdirSync } from "node:fs"
import { join } from "node:path"

import { Plugin } from "@opencode/plugin"

import { findMarker, loadConfig } from "./config"
import { registerHooks } from "./hooks"
import { registerCommands } from "./pursue"
import { registerTools } from "./tools"

const HERE = import.meta.dir

const ALLOW: Record<string, string[]> = {
  researcher: ["read", "glob", "grep", "webfetch", "websearch", "skill", "execute"],
  "physics-critic": ["read", "glob", "grep", "webfetch", "websearch", "skill", "execute"],
  implementer: ["read", "glob", "grep", "edit", "shell", "run", "run_tests", "log", "record", "skill", "execute", "question"],
  verifier: ["read", "glob", "grep", "shell", "run", "run_tests", "log", "record", "skill", "execute"],
  drafter: ["read", "glob", "grep", "edit", "shell", "run", "run_tests", "log", "record", "skill", "execute"],
}

function permissionsFor(id: string) {
  return [
    { action: "*", resource: "*", effect: "deny" as const },
    ...(ALLOW[id] ?? ["read", "glob", "grep"]).map((action) => ({
      action,
      resource: "*",
      effect: "allow" as const,
    })),
  ]
}

function parseFrontmatter(text: string): { data: Record<string, string>; body: string } {
  if (!text.startsWith("---")) return { data: {}, body: text }
  const end = text.indexOf("\n---", 3)
  if (end < 0) return { data: {}, body: text }
  const data: Record<string, string> = {}
  for (const line of text.slice(3, end).split(/\r?\n/)) {
    const m = line.match(/^([\w-]+):\s*(.*)$/)
    if (m) data[m[1]] = m[2].replace(/^["']|["']$/g, "")
  }
  return { data, body: text.slice(end + 4).trim() }
}

export default Plugin.define({
  id: "research-harness",
  async setup(ctx: any) {
    const marker = findMarker(ctx.location.directory)
    if (!marker) return // inert in non-research projects
    const cfg = loadConfig(marker)

    registerTools(ctx, cfg)
    registerHooks(ctx, cfg)
    registerCommands(ctx, cfg)

    const agentsDir = join(HERE, "agents")
    if (existsSync(agentsDir)) {
      await ctx.agent.transform((editor: any) => {
        for (const file of readdirSync(agentsDir)) {
          if (!file.endsWith(".md")) continue
          const id = file.replace(/\.md$/, "")
          const { data, body } = parseFrontmatter(readFileSync(join(agentsDir, file), "utf8"))
          editor.update(id, (agent: any) => {
            agent.description = data.description ?? id
            agent.mode = "subagent"
            agent.system = body
            agent.hidden = false
            agent.steps = cfg.limits.subagentSteps[id] ?? 20
            const model = cfg.models[id] || cfg.models.main || ""
            if (model.includes("/")) {
              const [providerID, ...rest] = model.split("/")
              agent.model = { providerID, id: rest.join("/") }
            }
            agent.permissions = permissionsFor(id)
          })
        }
      })
    }

    const skillsDir = join(HERE, "skills")
    if (existsSync(skillsDir)) {
      await ctx.skill.transform((editor: any) => {
        for (const dir of readdirSync(skillsDir)) {
          const skillFile = join(skillsDir, dir, "SKILL.md")
          if (!existsSync(skillFile)) continue
          const { data, body } = parseFrontmatter(readFileSync(skillFile, "utf8"))
          editor.add({
            id: dir,
            name: data.name ?? dir,
            description: data.description ?? "",
            path: skillFile,
            content: body,
          })
        }
      })
    }
  },
})
