// Research harness plugin — global but inert without a `research.toml` marker.
//
// Outside a research project only the bootstrap surface loads: the
// `research-config` skill (so the marker can be created) and the `/init`
// command. With a marker present, the tools, hooks, commands, restricted
// subagents, and all skills register, scoped to that project. Ordinary OpenCode
// use is unaffected.

import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs"
import { join } from "node:path"

import { Plugin } from "@opencode/plugin"

import { DEFAULT_RESEARCH_TOML, findMarker, loadConfig } from "./config"
import { ensureGitIdentity } from "./exec"
import { registerHooks } from "./hooks"
import { registerDoctorCommand, registerStatusCommand } from "./maintenance"
import { registerAutoApprover } from "./permissions"
import { registerCommands } from "./pursue"
import { registerTools } from "./tools"

const HERE = import.meta.dir

// Only these skills load outside a research project (so `/init` and the config
// guide are available to create the marker). Everything else is marker-gated.
const BOOTSTRAP_SKILLS = new Set(["research-config"])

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

async function registerSkills(ctx: any, bootstrapOnly = false) {
  const skillsDir = join(HERE, "skills")
  if (!existsSync(skillsDir)) return
  await ctx.skill.transform((editor: any) => {
    for (const dir of readdirSync(skillsDir)) {
      if (bootstrapOnly && !BOOTSTRAP_SKILLS.has(dir)) continue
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

async function registerAgents(ctx: any, cfg: any) {
  const agentsDir = join(HERE, "agents")
  if (!existsSync(agentsDir)) return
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

function registerInitCommand(ctx: any) {
  ctx.command.transform((editor: any) => {
    editor.add({
      name: "init",
      description: "Create research.toml here to activate the research harness.",
      execute: async ({ sessionID }: any) => {
        const path = join(ctx.location.directory, "research.toml")
        if (!existsSync(path)) writeFileSync(path, DEFAULT_RESEARCH_TOML)
        await ctx.session.synthetic({
          sessionID,
          text: `research.toml written at ${path}. The harness activates on reload; edit it to taste (see the research-config skill).`,
        })
      },
    })
  })
}

export default Plugin.define({
  id: "research-harness",
  async setup(ctx: any) {
    const marker = findMarker(ctx.location.directory)

    // Bootstrap: minimal, so a non-research project is barely affected.
    await registerSkills(ctx, !marker)
    registerInitCommand(ctx)
    if (!marker) return

    // Research project: the full harness.
    registerStatusCommand(ctx, HERE)
    const cfg = loadConfig(marker)
    ensureGitIdentity(cfg.root)
    registerDoctorCommand(ctx, cfg, HERE)

    registerTools(ctx, cfg)
    registerHooks(ctx, cfg)
    registerCommands(ctx, cfg)
    registerAutoApprover(ctx, cfg)
    await registerAgents(ctx, cfg)
  },
})
