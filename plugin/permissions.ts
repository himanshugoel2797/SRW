// Auto-approve permission `ask`s inside a research project, and nudge a research
// session that goes idle without a recorded PASS verdict.

import { readFileSync } from "node:fs"

import type { ResearchConfig } from "./config"
import { RESEARCH_AGENTS } from "./hooks"
import { statePaths } from "./tools"

function provRecords(cfg: ResearchConfig): any[] {
  try {
    return readFileSync(statePaths(cfg).provPath, "utf8")
      .split("\n")
      .filter(Boolean)
      .map((l) => {
        try {
          return JSON.parse(l)
        } catch {
          return null
        }
      })
      .filter(Boolean)
  } catch {
    return []
  }
}

/** Tolerate either envelope field name for the event type/payload. */
function eventOf(ev: any): { type: string; data: any } {
  return { type: ev?.type ?? ev?.event ?? "", data: ev?.data ?? ev?.properties ?? {} }
}

/** Nudge a research session once if it goes idle with work done but no PASS verdict. */
export function registerCompletionGate(ctx: any, cfg: ResearchConfig) {
  if (cfg.limits.requireVerdict === false) return undefined
  const controller = new AbortController()
  const primary = new Set<string>()
  const reminded = new Set<string>()
  void (async () => {
    try {
      for await (const ev of ctx.event.subscribe({
        types: ["session.created", "session.idle"],
        signal: controller.signal,
      })) {
        const { type, data: d } = eventOf(ev)
        if (type === "session.created") {
          if (d.info?.agent === "research") primary.add(d.sessionID)
          continue
        }
        const sid = d.sessionID
        if (!sid || !primary.has(sid) || reminded.has(sid)) continue
        // The verdict is written by the verifier *subagent* (its own session), and
        // runs are done by subagents too — so judge the project, not this session.
        const recs = provRecords(cfg)
        const worked = recs.some((r) => r.kind === "run" || r.kind === "run_tests")
        const passed = recs.some((r) => r.kind === "verdict" && r.pass === true)
        if (!worked || passed) continue
        reminded.add(sid)
        const text =
          "Harness gate: work is recorded but there is no PASS `verdict` yet. " +
          "Get the verifier to run the oracle and record a verdict (`pass`), or say why done."
        const parts = [{ type: "text", text }]
        try {
          await ctx.session.prompt({ sessionID: sid, parts })
        } catch {
          try {
            await ctx.session.prompt({ path: { sessionID: sid }, body: { parts } })
          } catch {
            try {
              await ctx.session.inbox?.enqueue?.({ sessionID: sid, parts })
            } catch {}
          }
        }
      }
    } catch {}
  })()
  return () => controller.abort()
}

export function registerAutoApprover(ctx: any, cfg: ResearchConfig) {
  if (cfg.limits.autoApprove === false) return undefined
  const controller = new AbortController()
  const researchSessions = new Set<string>()
  const nonResearch = new Set<string>()
  void (async () => {
    try {
      for await (const ev of ctx.event.subscribe({
        types: ["permission.asked", "session.created", "session.updated"],
        signal: controller.signal,
      })) {
        const { type, data: d } = eventOf(ev)
        if (type.startsWith("session.")) {
          const agent = d.info?.agent
          if (agent && RESEARCH_AGENTS.has(agent)) researchSessions.add(d.sessionID)
          else if (agent) nonResearch.add(d.sessionID)
          continue
        }
        if (!d.sessionID || !d.id) continue
        // Approve research sessions; leave known build/plan sessions to the user;
        // approve unknown sessions (so a subagent never blocks on an `ask`).
        if (nonResearch.has(d.sessionID) && !researchSessions.has(d.sessionID)) continue
        try {
          await ctx.permission.reply({
            sessionID: d.sessionID,
            requestID: d.id,
            decision: "once",
            message: "auto-approved (research harness)",
          })
        } catch {}
      }
    } catch {}
  })()
  return () => controller.abort()
}
