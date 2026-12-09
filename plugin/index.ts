// Research harness plugin — global, no marker file.
//
// Adds a `research` primary agent (select it like `build`/`plan`), a set of
// restricted subagents, skills, and enforcement tools/hooks. Ordinary OpenCode
// use is unaffected: `build`/`plan` and their defaults are untouched.

import { existsSync, readFileSync, readdirSync } from "node:fs"
import { join } from "node:path"

import { Plugin } from "@opencode/plugin"

import { loadConfig } from "./config"
import { registerHooks } from "./hooks"
import { registerAutoApprover, registerCompletionGate } from "./permissions"
import { registerTools } from "./tools"

const HERE = import.meta.dir

// Skills advertised to the model (loaded on demand). The method also lives in
// the `research` agent's system prompt, so it works even without a skill load.
const AUTOINVOKE_SKILLS = new Set(["research-loop", "validation"])

const ALLOW: Record<string, string[]> = {
  // The orchestrator delegates; it does not implement directly (no `edit`).
  research: [
    "read", "glob", "grep", "shell", "run", "run_tests", "log", "record",
    "skill", "execute", "question", "subagent", "webfetch", "websearch",
  ],
  architect: ["read", "glob", "grep", "edit", "shell", "run", "log", "record", "skill", "execute", "question"],
  oracle: ["read", "glob", "grep", "edit", "shell", "run", "run_tests", "log", "record", "skill", "execute"],
  researcher: ["read", "glob", "grep", "webfetch", "websearch", "skill", "execute"],
  "physics-critic": ["read", "glob", "grep", "webfetch", "websearch", "skill", "execute"],
  implementer: ["read", "glob", "grep", "edit", "shell", "run", "run_tests", "log", "record", "skill", "execute", "question"],
  verifier: ["read", "glob", "grep", "run", "run_tests", "log", "record", "verdict", "skill", "execute"],
  drafter: ["read", "glob", "grep", "edit", "shell", "run", "run_tests", "log", "record", "skill", "execute"],
}

// The only subagents the orchestrator may spawn (an explicit allowlist, not `*`).
// `explore` is the built-in read-only codebase explorer (fresh-context recon).
const SPAWNABLE = ["explore", "architect", "oracle", "implementer", "verifier", "researcher", "physics-critic", "drafter"]

function permissionsFor(id: string) {
  const rules: Array<{ action: string; resource: string; effect: "allow" | "deny" }> = [
    { action: "*", resource: "*", effect: "deny" },
    // External paths are checked against `external_directory` *before* read/edit;
    // allow it so the evaluate hook (temp dir / write_roots policy) can run.
    { action: "external_directory", resource: "*", effect: "allow" },
  ]
  for (const action of ALLOW[id] ?? ["read", "glob", "grep"]) {
    if (action === "subagent") {
      for (const s of SPAWNABLE) rules.push({ action, resource: s, effect: "allow" })
    } else {
      rules.push({ action, resource: "*", effect: "allow" })
    }
  }
  return rules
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

async function registerSkills(ctx: any) {
  const skillsDir = join(HERE, "skills")
  if (!existsSync(skillsDir)) return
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
        autoinvoke: AUTOINVOKE_SKILLS.has(dir),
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
        const primary = data.mode === "primary"
        agent.mode = primary ? "primary" : "subagent"
        agent.system = body
        agent.hidden = false
        if (!primary) agent.steps = cfg.limits.subagentSteps[id] ?? 20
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

export default Plugin.define({
  id: "research-harness",
  async setup(ctx: any) {
    const cfg = loadConfig(ctx)
    await registerSkills(ctx)
    registerTools(ctx, cfg)
    registerHooks(ctx, cfg)
    registerAutoApprover(ctx, cfg)
    registerCompletionGate(ctx, cfg)
    await registerAgents(ctx, cfg)
  },
})
