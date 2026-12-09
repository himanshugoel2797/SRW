import { expect, test } from "bun:test"

import { isWithinWriteRoots } from "./paths"

const ROOT = "/proj"
const ROOTS = ["src", "scripts", "tests", "docs"]
const STATE = ".srw-research"

const ok = (p: string) => isWithinWriteRoots(ROOT, ROOTS, STATE, p)

test("allows configured write roots and their subtrees", () => {
  expect(ok("src/a.py")).toBe(true)
  expect(ok("scripts/nested/deep/x.py")).toBe(true)
  expect(ok("/proj/tests/t.py")).toBe(true)
})

test("allows root-level files and the state dir", () => {
  expect(ok("research.toml")).toBe(true)
  expect(ok("README.md")).toBe(true)
  expect(ok(".srw-research/logs/x.log")).toBe(true)
})

test("allows paths outside the project root", () => {
  expect(ok("/tmp/scratch.txt")).toBe(true)
  expect(ok("../elsewhere/f.py")).toBe(true)
})

test("denies top-level dirs not in write_roots", () => {
  expect(ok("vendor/lib.py")).toBe(false)
  expect(ok("notebooks/n.ipynb")).toBe(false)
  expect(ok("/proj/build/out.bin")).toBe(false)
})

test("empty path is allowed", () => {
  expect(ok("")).toBe(true)
})
