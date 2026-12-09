// Skill provenance / staleness reporting.

import { existsSync, readFileSync } from "node:fs"
import { join } from "node:path"

import { findMarker, loadConfig } from "./config"

export function registerStatusCommand(ctx: any, here: string) {
  ctx.command.transform((editor: any) => {
    editor.add({
      name: "skills-status",
      description: "Report the recorded provenance and staleness of the SRW-derived skills.",
      execute: async ({ sessionID }: any) => {
        const manifestPath = join(here, "skills", "_sources.json")
        if (!existsSync(manifestPath)) {
          await ctx.session.synthetic({ sessionID, text: "no _sources.json manifest found" })
          return
        }
        const m = JSON.parse(readFileSync(manifestPath, "utf8"))
        const out: string[] = [
          `Derived skills recorded from ${m.source.repo} @ ${m.source.tag} (${m.source.commit}), srwpy ${m.source.srwpy_version}, generated ${m.generated}.`,
          `Skills: ${(m.skills ?? []).map((s: any) => s.id).join(", ")}`,
        ]

        let py = "python3"
        const marker = findMarker(ctx.location.directory)
        if (marker) {
          try {
            py = loadConfig(marker).env.python
          } catch {}
        }
        try {
          const p = Bun.spawnSync([py, "-c", "import srwpy; print(getattr(srwpy,'__version__','unknown'))"])
          const ver = ((p.stdout ?? "").toString() || (p.stderr ?? "").toString()).trim()
          out.push(`Installed srwpy via ${py}: ${ver}`)
          if (ver && ver !== "unknown" && ver !== m.source.srwpy_version) {
            out.push(
              `WARNING: installed srwpy ${ver} differs from recorded ${m.source.srwpy_version} — re-derive (see skill-maintenance).`,
            )
          }
        } catch (e: any) {
          out.push(`srwpy not importable via ${py}: ${e?.message ?? e}`)
        }
        await ctx.session.synthetic({ sessionID, text: out.join("\n") })
      },
    })
  })
}
