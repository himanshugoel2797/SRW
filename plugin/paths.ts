// Write-scope predicate: which paths may a restricted subagent edit?

import { isAbsolute, relative, resolve, sep } from "node:path"

/**
 * True when `p` is an acceptable edit target for a restricted subagent:
 * - inside the project root and under a configured write root,
 * - a root-level file (e.g. `research.toml`, `README.md`), or
 * - the harness state dir.
 *
 * Paths outside the project root are allowed too, so subagents can touch
 * `/tmp` and external tooling without being blocked. An empty path is allowed.
 */
export function isWithinWriteRoots(
  root: string,
  writeRoots: string[],
  stateDir: string,
  p: string,
): boolean {
  if (!p) return true
  const abs = isAbsolute(p) ? p : resolve(root, p)
  const rel = relative(root, abs)
  if (rel === "") return true
  if (rel.startsWith("..") || isAbsolute(rel)) return true // outside the project root
  const parts = rel.split(sep)
  if (parts.length === 1) return true // root-level file
  const top = parts[0]
  if (top === stateDir) return true
  return writeRoots.includes(top)
}

/** Human-readable reason a path was rejected, for the deny message. */
export function writeScopeHint(writeRoots: string[]): string {
  return `allowed: ${writeRoots.join(", ")}/, root-level files, or ${"the state dir"}`
}
