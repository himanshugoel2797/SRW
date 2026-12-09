// /pursue (plugin-driven goal loop) and helper commands.

import { existsSync } from "node:fs"
import { join } from "node:path"

import type { ResearchConfig } from "./config"
import { execCapture, git, gitCommit, tailLines } from "./exec"
import { statePaths } from "./tools"

function lastAssistantText(messages: any[]): string {
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]
    if ((m?.type ?? m?.role) !== "assistant") continue
    const parts = m.parts ?? m.content ?? []
    if (typeof parts === "string") return parts
    const texts = (parts as any[])
      .filter((p) => p?.type === "text")
      .map((p) => p.text ?? "")
    if (texts.length) return texts.join("\n")
  }
  return ""
}

function brief(goal: string, feedback: string): string {
  return [
    `Goal: ${goal}`,
    "",
    "Work incrementally. Use `run` (argv) and `run_tests` (it caches). Do not chain shell commands.",
    "Make the smallest change that advances the goal, prove it with a run or test, then stop.",
    feedback ? `\nPrevious verifier feedback:\n${feedback}` : "",
  ].join("\n")
}

async function verify(ctx: any, cfg: ResearchConfig, goal: string, diff: string) {
  const { logDir } = statePaths(cfg)
  let deterministic = ""
  if (existsSync(join(cfg.root, "tests"))) {
    const res = await execCapture([cfg.env.python, "-m", "pytest", "-q"], { cwd: cfg.root, logDir })
    if (res.code !== 0) {
      return { pass: false, detail: `deterministic: pytest failed\n${tailLines(res.text, 30)}` }
    }
    deterministic = "deterministic: pytest passed"
  }
  const v = await ctx.session.create({ title: "verify" })
  await ctx.session.switchAgent({ sessionID: v.id, agent: "verifier" })
  await ctx.session.prompt({
    sessionID: v.id,
    text: `Goal:\n${goal}\n\n${deterministic}\n\nWorking-tree diff (truncated):\n${diff.slice(0, 6000)}\n\nVerify the goal against the actual code. Prefer running things over reading. End with exactly: VERDICT: PASS or VERDICT: FAIL`,
  })
  await ctx.session.wait({ sessionID: v.id })
  const msgs = await ctx.session.context({ sessionID: v.id })
  const text = lastAssistantText(msgs)
  return { pass: /VERDICT:\s*PASS/i.test(text), detail: text.slice(-1500) }
}

async function pursue(ctx: any, cfg: ResearchConfig, parent: string, goal: string): Promise<string> {
  // Ensure a baseline commit so `git diff HEAD` and checkpoints work.
  if (git(cfg.root, ["rev-parse", "HEAD"]).code !== 0) {
    gitCommit(cfg.root, "pursue: baseline")
  }
  const deadline = Date.now() + cfg.limits.pursueBudgetSeconds * 1000
  let feedback = ""
  let lastDiff = ""
  for (let i = 1; i <= cfg.limits.maxPursueIters; i++) {
    if (Date.now() > deadline) return `pursue: time budget exhausted after ${i - 1} iteration(s).`
    const impl = await ctx.session.create({ title: `pursue #${i}: ${goal.slice(0, 40)}` })
    await ctx.session.switchAgent({ sessionID: impl.id, agent: "implementer" })
    await ctx.session.prompt({ sessionID: impl.id, text: brief(goal, feedback) })
    await ctx.session.wait({ sessionID: impl.id })

    const diff = git(cfg.root, ["diff", "HEAD"]).out + git(cfg.root, ["status", "--porcelain"]).out
    gitCommit(cfg.root, `pursue #${i}: ${goal.slice(0, 50)}`)

    const verdict = await verify(ctx, cfg, goal, diff)
    if (verdict.pass) return `pursue: PASS after ${i} iteration(s).\n\n${verdict.detail}`
    if (i > 1 && diff === lastDiff) {
      return `pursue: no progress detected at iteration ${i}.\n\n${verdict.detail}`
    }
    lastDiff = diff
    feedback = verdict.detail
  }
  return `pursue: best effort after ${cfg.limits.maxPursueIters} iteration(s).\n\n${feedback}`
}

export function registerCommands(ctx: any, cfg: ResearchConfig) {
  ctx.command.transform((editor: any) => {
    editor.add({
      name: "pursue",
      description: "Loop implementer→verifier until the goal is verified (or budget is spent).",
      execute: async ({ sessionID, prompt }: any) => {
        const goal = String(prompt?.text ?? "").trim()
        if (!goal) {
          await ctx.session.synthetic({
            sessionID,
            text: "usage: /pursue <goal>\n(loops implementer→verifier until verified; runs in the background)",
          })
          return
        }
        // The loop can run for many minutes; a blocking command request times
        // out client-side and shows nothing. Return immediately, deliver later.
        // `synthetic` starts a turn, so tell the agent to stand down to avoid it
        // duplicating the loop with its own subagents.
        await ctx.session.synthetic({
          sessionID,
          text:
            `pursue started — the harness is running the implementer→verifier loop in the background.\n` +
            `Goal: ${goal}\n` +
            `Reply in one line; do not launch subagents or edit files yourself — the harness is driving.`,
        })
        void pursue(ctx, cfg, sessionID, goal)
          .then((result) => ctx.session.synthetic({ sessionID, text: result }))
          .catch((e) =>
            ctx.session.synthetic({ sessionID, text: `pursue failed: ${e?.message ?? e}` }),
          )
      },
    })

    editor.add({
      name: "verify",
      description: "Independently verify the current changes with the read-only verifier subagent.",
      execute: async ({ sessionID, prompt, delivery }: any) => {
        await ctx.session.prompt({
          sessionID,
          delivery,
          text: `Use the verifier subagent to independently check the current changes${
            prompt?.text ? ` against: ${prompt.text}` : ""
          }. Prefer running over reading; require evidence.`,
        })
      },
    })

    for (const [name, directive] of Object.entries({
      study: "Use the researcher subagent to survey the literature, then the implementer subagent to run a study and the verifier to check it.",
      draft: "Use the drafter subagent to produce an internal draft (LaTeX) with figures generated from runs and every number linked to evidence.",
      lit: "Use the researcher subagent to search the literature and summarise findings with resolvable citations.",
    })) {
      editor.add({
        name,
        description: directive,
        execute: async ({ sessionID, prompt, delivery }: any) => {
          await ctx.session.prompt({
            sessionID,
            delivery,
            text: `${directive}\n\nTask: ${prompt?.text ?? ""}`,
          })
        },
      })
    }
  })
}
