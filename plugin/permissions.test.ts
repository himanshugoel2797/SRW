import { expect, test } from "bun:test"
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"

import type { ResearchConfig } from "./config"
import { registerCompletionGate } from "./permissions"
import { statePaths } from "./tools"

const cfg = (root: string) =>
  ({
    root,
    paths: { writeRoots: [], roleWriteRoots: {}, stateDir: ".research" },
    limits: { requireVerdict: true },
  }) as unknown as ResearchConfig

async function drive(provLines: any[]) {
  const root = mkdtempSync(join(tmpdir(), "rh-gate-"))
  const sp = statePaths(cfg(root))
  mkdirSync(join(root, ".research", "prov"), { recursive: true })
  writeFileSync(sp.provPath, provLines.map((l) => JSON.stringify(l)).join("\n") + "\n")
  const calls: any[] = []
  const events = [
    { type: "session.created", properties: { sessionID: "s1", info: { agent: "research" } } },
    { type: "session.idle", properties: { sessionID: "s1" } },
  ]
  const ctx = {
    event: { subscribe: () => (async function* () { for (const e of events) yield e })() },
    session: { prompt: async (m: any) => void calls.push(m) },
  }
  registerCompletionGate(ctx, cfg(root))
  await new Promise((r) => setTimeout(r, 20))
  return calls
}

test("nudges a research session with work but no PASS verdict", async () => {
  expect((await drive([{ session: "sub", kind: "run", argv: ["x"] }])).length).toBe(1)
})

test("no nudge when a PASS verdict is recorded", async () => {
  expect(
    (await drive([
      { session: "sub", kind: "run" },
      { session: "ver", kind: "verdict", pass: true },
    ])).length,
  ).toBe(0)
})

test("no nudge when nothing has run yet", async () => {
  expect((await drive([])).length).toBe(0)
})
