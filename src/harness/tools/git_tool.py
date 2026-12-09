"""Git tool."""

from __future__ import annotations

from ..context import Context
from .base import Tool, schema


def git(ctx: Context, args: dict) -> dict:
    action = args["action"]
    if action == "status":
        return {"clean": ctx.repo.is_clean(), "status": ctx.repo.status()}
    if action == "commit":
        if not ctx.repo.is_repo():
            ctx.repo.init()
        sha = ctx.repo.commit(args.get("message") or "harness checkpoint")
        return {"commit": sha}
    if action == "diff":
        return {"diff": ctx.repo.diff()}
    if action == "init":
        ctx.repo.init()
        return {"initialised": str(ctx.repo.root)}
    return {"error": f"unknown action {action!r}"}


def register(reg) -> None:
    reg.register(
        Tool(
            "git",
            "Git: status | commit | diff | init.",
            schema(
                {"action": {"type": "string", "enum": ["status", "commit", "diff", "init"]}, "message": {"type": "string"}},
                ["action"],
            ),
            git,
        )
    )
