#!/usr/bin/env python3
"""CI checks: skill/agent frontmatter, manifest, config, non-empty plugin modules."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
errors: list[str] = []


def frontmatter(text: str) -> dict[str, str]:
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    fm: dict[str, str] = {}
    for line in text[3:end].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fm[k.strip()] = v.strip()
    return fm


skills_dir = ROOT / "plugin" / "skills"
for d in sorted(p for p in skills_dir.iterdir() if p.is_dir()):
    skill = d / "SKILL.md"
    if not skill.is_file():
        errors.append(f"skill {d.name}: missing SKILL.md")
        continue
    fm = frontmatter(skill.read_text())
    for key in ("name", "description"):
        if not fm.get(key):
            errors.append(f"skill {d.name}: SKILL.md missing '{key}'")

manifest = skills_dir / "_sources.json"
if manifest.is_file():
    try:
        json.loads(manifest.read_text())
    except json.JSONDecodeError as exc:
        errors.append(f"_sources.json invalid JSON: {exc}")

for agent in sorted((ROOT / "plugin" / "agents").glob("*.md")):
    if not frontmatter(agent.read_text()).get("description"):
        errors.append(f"agent {agent.name}: missing frontmatter description")

try:
    tomllib.loads((ROOT / "research.toml").read_text())
except Exception as exc:  # noqa: BLE001
    errors.append(f"research.toml: {exc}")

for ts in sorted((ROOT / "plugin").glob("*.ts")):
    if not ts.read_text().strip():
        errors.append(f"plugin/{ts.name}: empty")

if errors:
    print("FAIL:")
    for e in errors:
        print(" -", e)
    sys.exit(1)
print("OK: skills, agents, manifest, config validated")
