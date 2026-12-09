import { expect, test } from "bun:test"

import { loadConfig } from "./config"

const ctx = (options: any = {}, dir = "/proj") => ({ location: { directory: dir }, options })

test("defaults are safe and self-contained (no marker file)", () => {
  const cfg = loadConfig(ctx())
  expect(cfg.root).toBe("/proj")
  expect(cfg.limits.maxTestRunsPerTask).toBe(6)
  expect(cfg.limits.compoundShell).toBe("ask")
  expect(cfg.limits.autoApprove).toBe(true)
  expect(cfg.paths.writeRoots).toContain("specs")
  expect(cfg.paths.stateDir).toBe(".srw-research")
  expect(cfg.env.python).toBe("python3")
})

test("plugin options override the defaults", () => {
  const cfg = loadConfig(
    ctx({ max_test_runs_per_task: 3, compound_shell: "bogus", auto_approve: false, python: "/x/python" }),
  )
  expect(cfg.limits.maxTestRunsPerTask).toBe(3)
  expect(cfg.limits.compoundShell).toBe("ask") // invalid value falls back
  expect(cfg.limits.autoApprove).toBe(false)
  expect(cfg.env.python).toBe("/x/python")
})

test("subagent steps have defaults and accept overrides", () => {
  const cfg = loadConfig(ctx({ subagent_steps: { implementer: 7 } }))
  expect(cfg.limits.subagentSteps.verifier).toBe(40)
  expect(cfg.limits.subagentSteps.implementer).toBe(7)
})
