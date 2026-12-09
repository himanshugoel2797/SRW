// Write-scope predicate: which paths may a restricted agent edit?
//
// General by default — no assumed directory layout. A restricted agent may edit
// anywhere inside the project root, plus the harness state dir and the OS temp
// dir. `write_roots` is an *extra* allowlist for the rare case where a task must
// reach outside the project (e.g. an editable package checked out elsewhere).

import { tmpdir } from "node:os"
import { isAbsolute, relative, resolve, sep } from "node:path"

/** True when `child` is `parent` or lies under it (both absolute). */
function isUnder(parent: string, child: string): boolean {
  if (child === parent) return true
  return child.startsWith(parent.endsWith(sep) ? parent : parent + sep)
}

/**
 * True when `p` is an acceptable edit target for a restricted agent:
 * - any path inside the project root (any depth — no directory layout assumed);
 * - the OS temp dir, or a configured extra root.
 *
 * The harness state dir is **excluded**: the harness itself writes logs, cache,
 * and provenance there, so agents editing it would let them tamper with evidence.
 * An empty path is allowed. Paths outside the project root are allowed only under
 * the temp dir or an absolute `write_roots` entry.
 */
export function isWithinWriteRoots(
  root: string,
  writeRoots: string[],
  stateDir: string,
  p: string,
): boolean {
  if (!p) return true
  const abs = isAbsolute(p) ? p : resolve(root, p)

  const state = resolve(root, stateDir)
  if (isUnder(state, abs)) return false // harness-owned
  if (isUnder(tmpdir(), abs)) return true
  for (const r of writeRoots) {
    if (isAbsolute(r) && isUnder(resolve(r), abs)) return true
  }

  const rel = relative(root, abs)
  if (rel === "") return true
  if (rel === ".." || rel.startsWith(".." + sep) || isAbsolute(rel)) return false // outside the project root

  const parts = rel.split(sep)
  if (parts.length === 1) return true // root-level file
  if (writeRoots.length === 0) return true // no layout restriction
  return writeRoots.includes(parts[0])
}

/** Human-readable reason a path was rejected, for the deny message. */
export function writeScopeHint(writeRoots: string[]): string {
  const base = "any path under the project (state dir excluded), root-level files, or the temp dir"
  return writeRoots.length ? `allowed: ${base}, or write_roots (${writeRoots.join(", ")})` : `allowed: ${base}`
}
