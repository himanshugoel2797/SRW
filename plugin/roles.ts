// Role → tool allowlist and permission ruleset. No @opencode/plugin import, so it
// is unit-testable without the plugin runtime.

export const ALLOW: Record<string, string[]> = {
  // The orchestrator delegates; it does not implement directly (no `edit`).
  research: [
    "read", "glob", "grep", "shell", "run", "run_tests", "log", "record",
    "skill", "execute", "question", "subagent", "webfetch", "websearch",
  ],
  architect: ["read", "glob", "grep", "edit", "shell", "run", "log", "record", "skill", "execute", "question"],
  oracle: ["read", "glob", "grep", "edit", "shell", "run", "run_tests", "log", "record", "skill", "execute"],
  researcher: ["read", "glob", "grep", "webfetch", "websearch", "skill", "execute"],
  "physics-critic": ["read", "glob", "grep", "webfetch", "websearch", "skill", "execute"],
  implementer: ["read", "glob", "grep", "edit", "shell", "run", "run_tests", "log", "record", "skill", "execute", "question"],
  verifier: ["read", "glob", "grep", "run", "run_tests", "log", "record", "verdict", "skill", "execute"],
  drafter: ["read", "glob", "grep", "edit", "shell", "run", "run_tests", "log", "record", "skill", "execute"],
}

// The only subagents the orchestrator may spawn (an explicit allowlist, not `*`).
// `explore` is the built-in read-only codebase explorer (fresh-context recon).
export const SPAWNABLE = [
  "explore", "architect", "oracle", "implementer", "verifier", "researcher", "physics-critic", "drafter",
]

export interface PermissionRule {
  action: string
  resource: string
  effect: "allow" | "deny"
}

export function permissionsFor(id: string): PermissionRule[] {
  const rules: PermissionRule[] = [
    { action: "*", resource: "*", effect: "deny" },
    // External paths are checked against `external_directory` *before* read/edit;
    // allow it so the evaluate hook (temp dir / write_roots policy) can run.
    { action: "external_directory", resource: "*", effect: "allow" },
  ]
  for (const action of ALLOW[id] ?? ["read", "glob", "grep"]) {
    if (action === "subagent") {
      for (const s of SPAWNABLE) rules.push({ action, resource: s, effect: "allow" })
    } else {
      rules.push({ action, resource: "*", effect: "allow" })
    }
  }
  return rules
}
