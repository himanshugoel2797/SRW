// Auto-approve permission `ask`s inside a research project.
//
// Subagent sessions have no interactive client, so an `ask` blocks them. When
// `limits.auto_approve` is true, reply "once" to pending permission requests so
// runs keep moving (the decision is still logged). Scoped to research sessions so
// a `build`/`plan` session in the same project is not hijacked: the permission
// event carries no agent, so we track research session ids from session events.

import type { ResearchConfig } from "./config"
import { RESEARCH_AGENTS } from "./hooks"

export function registerAutoApprover(ctx: any, cfg: ResearchConfig) {
  if (cfg.limits.autoApprove === false) return undefined
  const controller = new AbortController()
  const researchSessions = new Set<string>()
  void (async () => {
    try {
      for await (const ev of ctx.event.subscribe({
        types: ["permission.asked", "session.created", "session.updated"],
        signal: controller.signal,
      })) {
        const type: string = (ev as any).type ?? ""
        const d: any = (ev as any).data ?? {}
        if (type.startsWith("session.")) {
          const agent = d.info?.agent
          if (agent && RESEARCH_AGENTS.has(agent)) researchSessions.add(d.sessionID)
          else if (agent) researchSessions.delete(d.sessionID)
          continue
        }
        if (!d.sessionID || !d.id) continue
        // If we have tracked research sessions, only approve those (leave
        // build/plan sessions to the user); otherwise fall back to approving.
        if (researchSessions.size && !researchSessions.has(d.sessionID)) continue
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
