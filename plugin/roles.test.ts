import { expect, test } from "bun:test"

import { permissionsFor } from "./roles"

test("permissions deny by default, allow external_directory, and scope subagent", () => {
  const rules = permissionsFor("research")
  expect(rules[0]).toEqual({ action: "*", resource: "*", effect: "deny" })
  expect(rules).toContainEqual({ action: "external_directory", resource: "*", effect: "allow" })
  // subagent is an explicit allowlist, not `*`
  expect(rules).toContainEqual({ action: "subagent", resource: "architect", effect: "allow" })
  expect(rules.some((r) => r.action === "subagent" && r.resource === "*")).toBe(false)
})

test("verifier has no edit; research has no edit", () => {
  const actions = (id: string) => new Set(permissionsFor(id).map((r) => r.action))
  expect(actions("verifier").has("edit")).toBe(false)
  expect(actions("research").has("edit")).toBe(false)
  expect(actions("implementer").has("edit")).toBe(true)
})
