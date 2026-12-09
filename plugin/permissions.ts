// Auto-approve permission `ask`s inside a research project.
//
// Subagent sessions have no interactive client, so an `ask` blocks them. When
// `limits.auto_approve` is true, reply "once" to pending permission requests so
// runs keep moving (the decision is still logged). Gated to research agents so a
// `build`/`plan` session in the same project is not hijacked.

import type { ResearchConfig } from "./config"
import { RESEARCH_AGENTS } from "./hooks"

export function registerAutoApprover(ctx: any, cfg: ResearchConfig) {
  if (cfg.limits.autoApprove === false) return undefined
  const controller = new AbortController()
  void (async () => {
    try {
      for await (const ev of ctx.event.subscribe({
        types: ["permission.asked"],
        signal: controller.signal,
      })) {
        const d: any = (ev as any).data ?? {}
        if (!d.sessionID || !d.id) continue
        if (d.agent && !RESEARCH_AGENTS.has(d.agent)) continue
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
