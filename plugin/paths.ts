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
 * - any path inside the project root (any depth — no directory layout assumed),
 *   subject to `writeRoots` when non-empty;
 * - outside the project: the OS temp dir or an absolute `write_roots` entry.
 *
 * The harness state dir is **excluded** (the harness writes logs/cache/provenance
 * there, so agents editing it could tamper with evidence). An empty path is
 * allowed.
 */
export function isWithinWriteRoots(
  root: string,
  writeRoots: string[],
  stateDir: string,
  p: string,
): boolean {
  if (!p) return true
  const abs = isAbsolute(p) ? p : resolve(root, p)

  if (isUnder(resolve(root, stateDir), abs)) return false // harness-owned

  const rel = relative(root, abs)
  const insideRoot = rel === "" || (!rel.startsWith(".." + sep) && rel !== ".." && !isAbsolute(rel))
  if (insideRoot) {
    const parts = rel.split(sep)
    if (parts.length === 1) return true // root-level file
    if (writeRoots.length === 0) return true // no layout restriction
    return writeRoots.includes(parts[0])
  }

  if (isUnder(tmpdir(), abs)) return true
  for (const r of writeRoots) {
    if (isAbsolute(r) && isUnder(resolve(r), abs)) return true
  }
  return false
}

/** Human-readable reason a path was rejected, for the deny message. */
export function writeScopeHint(writeRoots: string[]): string {
  const base = "any path under the project (state dir excluded), root-level files, or the temp dir"
  return writeRoots.length ? `allowed: ${base}, or write_roots (${writeRoots.join(", ")})` : `allowed: ${base}`
}
