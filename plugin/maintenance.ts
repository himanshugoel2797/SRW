// Skill provenance / staleness reporting + a project health check.

import { existsSync, readFileSync, readdirSync } from "node:fs"
import { join } from "node:path"

import type { ResearchConfig } from "./config"
import { findMarker, loadConfig } from "./config"
import { git } from "./exec"
import { statePaths } from "./tools"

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

/** `/doctor` — one-shot health check so a broken project is obvious up front. */
export function registerDoctorCommand(ctx: any, cfg: ResearchConfig, here: string) {
  ctx.command.transform((editor: any) => {
    editor.add({
      name: "doctor",
      description: "Report harness health: config, python/srwpy, git, state dir, and skills.",
      execute: async ({ sessionID }: any) => {
        const out: string[] = [`root: ${cfg.root}`, `python: ${cfg.env.python}`]
        const models = Object.entries(cfg.models)
          .filter(([, v]) => v)
          .map(([k, v]) => `${k}=${v}`)
          .join(", ")
        out.push(`models: ${models || "(all inherit the session model)"}`)
        out.push(
          `limits: max_test_runs=${cfg.limits.maxTestRunsPerTask} run_gate_s=${cfg.limits.runGateSeconds} ` +
            `compound_shell=${cfg.limits.compoundShell} auto_approve=${cfg.limits.autoApprove} ` +
            `max_pursue_iters=${cfg.limits.maxPursueIters}`,
        )
        out.push(`write_roots: ${cfg.paths.writeRoots.join(", ")}`)

        try {
          const p = Bun.spawnSync([
            cfg.env.python,
            "-c",
            "import sys,srwpy; print(sys.version.split()[0], getattr(srwpy,'__version__','unknown'))",
          ])
          const s = ((p.stdout ?? "").toString() || (p.stderr ?? "").toString()).trim()
          out.push(`python/srwpy: ${s || "(no output)"}`)
        } catch (e: any) {
          out.push(`python/srwpy: ERROR ${e?.message ?? e}`)
        }

        const head = git(cfg.root, ["rev-parse", "--short", "HEAD"]).out.trim() || "(no commits)"
        const id = git(cfg.root, ["config", "user.email"]).out.trim() || "(unset)"
        out.push(`git: HEAD ${head}, commit identity ${id}`)

        const { logDir, cachePath, provPath } = statePaths(cfg)
        const logs = existsSync(logDir) ? readdirSync(logDir).length : 0
        let prov = 0
        if (existsSync(provPath)) {
          try {
            prov = readFileSync(provPath, "utf8").split("\n").filter(Boolean).length
          } catch {}
        }
        let cache = 0
        if (existsSync(cachePath)) {
          try {
            cache = Object.keys(JSON.parse(readFileSync(cachePath, "utf8"))).filter((k) => k !== "__runs").length
          } catch {}
        }
        out.push(`state: ${cfg.paths.stateDir} (${logs} logs, ${prov} provenance, ${cache} cache entries)`)

        const skillsDir = join(here, "skills")
        const skills = existsSync(skillsDir)
          ? readdirSync(skillsDir).filter((d) => existsSync(join(skillsDir, d, "SKILL.md"))).length
          : 0
        out.push(`skills available: ${skills}`)

        await ctx.session.synthetic({ sessionID, text: out.join("\n") })
      },
    })
  })
}
