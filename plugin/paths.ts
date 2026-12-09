// Write-scope predicate: which paths may a restricted agent edit?
//
// General by default — no assumed directory layout. A restricted agent may edit
// anywhere inside the project root, plus the OS temp dir. When `write_roots` is
// non-empty it *restricts* in-root writes to those top-level names, and may add
// absolute external trees.

import { realpathSync } from "node:fs"
import { tmpdir } from "node:os"
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path"

/** Absolute, symlink-resolved path — resolving the nearest existing ancestor. */
function canonical(p: string): string {
  let abs = resolve(p)
  const tail: string[] = []
  for (;;) {
    try {
      return tail.length ? join(realpathSync(abs), ...tail.reverse()) : realpathSync(abs)
    } catch {
      const parent = dirname(abs)
      if (parent === abs) return resolve(p)
      tail.push(basename(abs))
      abs = parent
    }
  }
}

/** True when `child` is `parent` or lies under it (both canonical/absolute). */
function isUnder(parent: string, child: string): boolean {
  if (child === parent) return true
  return child.startsWith(parent.endsWith(sep) ? parent : parent + sep)
}

/**
 * True when `p` is an acceptable edit target for a restricted agent:
 * - any path inside the project root (any depth — no directory layout assumed),
 *   restricted to `writeRoots` when that is non-empty;
 * - outside the project: the OS temp dir or an absolute `write_roots` entry.
 *
 * The harness state dir is **excluded** (harness-owned). Paths are canonicalised
 * (realpath) so `..` and symlinks cannot escape. An empty path is allowed.
 */
export function isWithinWriteRoots(
  root: string,
  writeRoots: string[],
  stateDir: string,
  p: string,
): boolean {
  if (!p) return true
  const R = canonical(root)
  const abs = canonical(resolve(root, p))

  if (isUnder(canonical(resolve(root, stateDir)), abs)) return false // harness-owned

  const rel = relative(R, abs)
  const insideRoot = rel === "" || (rel !== ".." && !rel.startsWith(".." + sep) && !isAbsolute(rel))
  if (insideRoot) {
    const parts = rel.split(sep)
    if (parts.length === 1) return true // root-level file
    const relRoots = writeRoots.filter((r) => !isAbsolute(r))
    if (relRoots.length === 0) return true // no layout restriction
    return relRoots.includes(parts[0])
  }

  if (isUnder(canonical(tmpdir()), abs)) return true
  for (const r of writeRoots) {
    if (isAbsolute(r) && isUnder(canonical(r), abs)) return true
  }
  return false
}

/** Human-readable reason a path was rejected, for the deny message. */
export function writeScopeHint(writeRoots: string[]): string {
  const relRoots = writeRoots.filter((r) => !isAbsolute(r))
  const scoped = relRoots.length ? `paths under ${relRoots.join("/, ")}/` : "any path under the project"
  return `allowed: ${scoped} (state dir excluded), root-level files, or the temp dir`
}
