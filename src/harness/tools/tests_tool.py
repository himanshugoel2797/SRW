"""Test tool — the only sanctioned way to run tests (throttled + cached)."""

from __future__ import annotations

from .. import exec as exec_mod
from ..context import Context
from .base import Tool, schema


def run_tests(ctx: Context, args: dict) -> dict:
    paths = [str(p) for p in (args.get("paths") or [])]
    force = bool(args.get("force"))
    policy = ctx.settings.policy.tests

    argv = [ctx.python, "-m", "pytest", "-q", *paths]
    key = ctx.test_cache.input_digest(
        ctx.repo,
        paths or ["."],
        argv,
        ["PATH"],
        toolchain_id=f"{ctx.python}",
    )

    budget_hit = (not force) and ctx.test_cache.runs_in_task(ctx.session_id) >= policy.max_runs
    decision = ctx.test_cache.decide(key, policy, force=force)

    if decision.action in ("cached_pass", "cached_fail") or (budget_hit and decision.action != "run"):
        ctx.test_cache.note(key, "cached")
        return {
            "action": decision.action,
            "reason": decision.reason,
            "log_path": decision.log_path,
            "note": "not executed; inputs unchanged"
            if decision.action == "cached_pass"
            else decision.reason,
        }

    if decision.action == "throttled" or budget_hit:
        ctx.test_cache.note(key, "throttled")
        return {"action": "throttled", "reason": decision.reason, "log_path": decision.log_path}

    ctx.test_cache.note(key, "run")
    res = exec_mod.run(argv, cwd=ctx.root, log_dir=ctx.log_dir, preview_lines=ctx.preview_lines)
    status = "pass" if res.exit_code == 0 else "fail"
    ctx.test_cache.record(key, status, res.exit_code, str(res.log_path))
    return {"action": "run", "status": status, "reason": "inputs changed or no prior result", **res.as_dict()}


def register(reg) -> None:
    reg.register(
        Tool(
            "run_tests",
            "Run the test suite. Throttled/cached by input hash; set force=true to bypass.",
            schema(
                {
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "force": {"type": "boolean"},
                }
            ),
            run_tests,
        )
    )
