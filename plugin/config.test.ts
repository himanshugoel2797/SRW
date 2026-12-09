import { expect, test } from "bun:test"
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { DEFAULT_RESEARCH_TOML, MARKER, findMarker, loadConfig } from "./config"

function tmp(): string {
  return mkdtempSync(join(tmpdir(), "rh-"))
}

test("findMarker walks up to the project root", () => {
  const root = tmp()
  const nested = join(root, "a", "b")
  mkdirSync(nested, { recursive: true })
  writeFileSync(join(root, MARKER), DEFAULT_RESEARCH_TOML)
  expect(findMarker(nested)).toBe(join(root, MARKER))
})

test("findMarker returns null without a marker", () => {
  expect(findMarker(tmp())).toBeNull()
})

test("loadConfig yields safe defaults for an empty file", () => {
  const root = tmp()
  const marker = join(root, MARKER)
  writeFileSync(marker, "")
  const cfg = loadConfig(marker)
  expect(cfg.root).toBe(root)
  expect(cfg.limits.maxTestRunsPerTask).toBe(6)
  expect(cfg.limits.compoundShell).toBe("ask")
  expect(cfg.limits.autoApprove).toBe(true)
  expect(cfg.paths.stateDir).toBe(".srw-research")
  expect(cfg.env.python).toBe("python3")
})

test("loadConfig reads overrides and rejects an invalid compound_shell", () => {
  const root = tmp()
  const marker = join(root, MARKER)
  writeFileSync(
    marker,
    ['[limits]', 'compound_shell = "bogus"', "max_test_runs_per_task = 3", "auto_approve = false", "", '[env]', 'python = ".env/bin/python"'].join("\n"),
  )
  const cfg = loadConfig(marker)
  expect(cfg.limits.compoundShell).toBe("ask")
  expect(cfg.limits.maxTestRunsPerTask).toBe(3)
  expect(cfg.limits.autoApprove).toBe(false)
  expect(cfg.env.python).toBe(".env/bin/python")
})

test("the shipped default template parses", () => {
  const root = tmp()
  const marker = join(root, MARKER)
  writeFileSync(marker, DEFAULT_RESEARCH_TOML)
  const cfg = loadConfig(marker)
  expect(cfg.paths.writeRoots.length).toBeGreaterThan(0)
})
