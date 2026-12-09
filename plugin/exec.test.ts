import { expect, test } from "bun:test"
import { mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { treeHash } from "./exec"

test("treeHash changes when an untracked file's content changes", () => {
  const root = mkdtempSync(join(tmpdir(), "rh-hash-"))
  const g = (a: string) => Bun.spawnSync(["git", "-C", root, ...a.split(" ")])
  g("init -q")
  g("config user.email a@b")
  g("config user.name t")
  writeFileSync(join(root, "a.txt"), "1")
  g("add -A")
  g("commit -qm x")

  const h0 = treeHash(root)
  writeFileSync(join(root, "new.py"), "x=1") // untracked
  const h1 = treeHash(root)
  expect(h1).not.toBe(h0)

  writeFileSync(join(root, "new.py"), "x=2") // change untracked content
  const h2 = treeHash(root)
  expect(h2).not.toBe(h1) // the bug: `git diff HEAD` ignored untracked contents
})
