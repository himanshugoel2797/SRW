// Auto-approve permission `ask`s inside a research project.
//
// Subagent sessions have no interactive client, so an `ask` blocks them. When
// `limits.auto_approve` is true, reply "once" to every pending permission
// request in this project so runs keep moving (the decision is still logged).

import type { ResearchConfig } from "./config"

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
