// Research tools: run (argv + full log), log, run_tests (throttled), record (provenance).

import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { dirname, join, resolve } from "node:path"

import type { ResearchConfig } from "./config"
import { execCapture, headLines, readLog, tailLines, treeHash } from "./exec"

interface CacheEntry {
  status: string
  logPath: string
  finished: number
}

export function statePaths(cfg: ResearchConfig) {
  const state = join(cfg.root, cfg.paths.stateDir)
  return {
    state,
    logDir: join(state, "logs"),
    cachePath: join(state, "cache.json"),
    provPath: join(state, "prov", "runs.jsonl"),
  }
}

function readCache(path: string): Record<string, any> {
  try {
    return existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : {}
  } catch {
    return {}
  }
}

export function registerTools(ctx: any, cfg: ResearchConfig) {
  const { logDir, cachePath, provPath } = statePaths(cfg)

  ctx.tool.transform((editor: any) => {
    editor.add({
      name: "run",
      description:
        "Run one program with argv (no shell chaining). Full stdout+stderr is captured to a log file; you get exit code, a head/tail preview, and log_path.",
      input: {
        type: "object",
        properties: {
          command: { type: "string", description: "Program to execute (argv[0])." },
          args: { type: "array", items: { type: "string" } },
          cwd: { type: "string" },
          timeout_s: { type: "number" },
          env: { type: "object", additionalProperties: { type: "string" } },
        },
        required: ["command"],
        additionalProperties: false,
      },
      execute: async (input: any, context: any) => {
        const argv = [String(input.command), ...((input.args as string[]) ?? [])]
        await ctx.permission.assert({
          sessionID: context.sessionID,
          agent: context.agent,
          source: { type: "tool", messageID: context.messageID, id: context.id },
          action: "run",
          resources: [String(input.command)],
        })
        const res = await execCapture(argv, {
          cwd: input.cwd ? resolve(cfg.root, input.cwd) : cfg.root,
          env: input.env,
          timeoutMs: input.timeout_s ? Number(input.timeout_s) * 1000 : undefined,
          logDir,
        })
        return {
          content: JSON.stringify({
            exit_code: res.code,
            timed_out: res.timedOut,
            duration_s: +(res.durationMs / 1000).toFixed(2),
            log_path: res.logPath,
            head: headLines(res.text, 15),
            tail: tailLines(res.text, 60),
          }),
        }
      },
    })

    editor.add({
      name: "log",
      description: "Inspect a captured log file (grep/tail/head) without re-running the command.",
      input: {
        type: "object",
        properties: {
          path: { type: "string" },
          grep: { type: "string" },
          tail: { type: "number" },
          head: { type: "number" },
        },
        required: ["path"],
        additionalProperties: false,
      },
      execute: async (input: any) => ({
        content: readLog(resolve(cfg.root, String(input.path)), {
          grep: input.grep,
          tail: input.tail,
          head: input.head,
        }),
      }),
    })

    editor.add({
      name: "run_tests",
      description:
        "Run pytest, throttled and cached by input hash. Refuses a re-run when nothing changed. Use force=true to bypass.",
      input: {
        type: "object",
        properties: {
          paths: { type: "array", items: { type: "string" } },
          force: { type: "boolean" },
        },
        additionalProperties: false,
      },
      execute: async (input: any, context: any) => {
        const paths = (input.paths as string[]) ?? []
        const argv = [cfg.env.python, "-m", "pytest", "-q", ...paths]
        const key = treeHash(cfg.root, paths.length ? paths : undefined) + "|" + JSON.stringify(argv)
        const cache = readCache(cachePath)
        const force = input.force === true
        const prior = cache[key] as CacheEntry | undefined
        const runs = cache.__runs?.[context.sessionID] ?? 0

        if (!force && prior && prior.status === "pass") {
          return {
            content: JSON.stringify({
              action: "cached_pass",
              reason: "identical inputs already passed",
              log_path: prior.logPath,
              note: "not executed",
            }),
          }
        }
        if (!force && runs >= cfg.limits.maxTestRunsPerTask) {
          return {
            content: JSON.stringify({
              action: "throttled",
              reason: `max_test_runs_per_task (${cfg.limits.maxTestRunsPerTask}) reached`,
              log_path: prior?.logPath,
            }),
          }
        }

        await ctx.permission.assert({
          sessionID: context.sessionID,
          agent: context.agent,
          source: { type: "tool", messageID: context.messageID, id: context.id },
          action: "run_tests",
          resources: ["pytest"],
        })
        const res = await execCapture(argv, { cwd: cfg.root, logDir })
        const status = res.code === 0 ? "pass" : "fail"
        cache[key] = { status, logPath: res.logPath, finished: Date.now() }
        cache.__runs = { ...(cache.__runs ?? {}), [context.sessionID]: runs + 1 }
        mkdirSync(dirname(cachePath), { recursive: true })
        writeFileSync(cachePath, JSON.stringify(cache))
        return {
          content: JSON.stringify({
            action: "run",
            status,
            exit_code: res.code,
            log_path: res.logPath,
            tail: tailLines(res.text, 60),
          }),
        }
      },
    })

    editor.add({
      name: "record",
      description: "Append a provenance record for a run, build, test, or analysis.",
      input: {
        type: "object",
        properties: {
          kind: { type: "string" },
          params: { type: "object" },
          metrics: { type: "object" },
          outputs: { type: "array", items: { type: "string" } },
          note: { type: "string" },
        },
        required: ["kind"],
        additionalProperties: false,
      },
      execute: async (input: any, context: any) => {
        const rec = {
          ts: new Date().toISOString(),
          session: context.sessionID,
          agent: context.agent,
          ...input,
        }
        mkdirSync(dirname(provPath), { recursive: true })
        appendFileSync(provPath, JSON.stringify(rec) + "\n")
        return { content: JSON.stringify({ recorded: rec.ts, path: provPath }) }
      },
    })
  })
}
