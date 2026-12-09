"""Self-evaluation: does the harness actually enforce what it claims?

This is the harness's own acceptance test — it proves the discipline holds
without an LLM in the loop.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from .config import EnvSettings, Settings
from .context import Context
from .tools import build_registry
from .vcs import GitRepo


def _fresh_ctx(root: Path) -> Context:
    s = Settings()
    s.workspace.root = str(root)
    s.env = EnvSettings(manager="system", python=sys.executable)
    return Context.build(s, None)


def _check_log_capture() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as d:
        ctx = _fresh_ctx(Path(d))
        reg = build_registry()
        r = reg.dispatch(ctx, "run", {"command": "seq", "args": ["1", "3000"]})
        res = r["result"]
        full = Path(res["log_path"]).read_text().splitlines()
        ok = len(full) >= 3000 and res["tail"].strip().splitlines()[-1] == "3000"
        return ok, f"full log {len(full)} lines, tail bounded to {len(res['tail'].splitlines())}"


def _check_test_throttle() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ctx = _fresh_ctx(root)
        ctx.repo.init()
        reg = build_registry()
        (root / "tests").mkdir()
        (root / "tests" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
        (root / "tests" / "test_calc.py").write_text(
            "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
        )
        first = reg.dispatch(ctx, "run_tests", {})["result"]["action"]
        second = reg.dispatch(ctx, "run_tests", {})["result"]["action"]
        (root / "tests" / "calc.py").write_text("def add(a, b):\n    return a + b + 0\n")
        third = reg.dispatch(ctx, "run_tests", {})["result"]["action"]
        ok = first == "run" and second == "cached_pass" and third == "run"
        return ok, f"run->{first}, unchanged->{second}, changed->{third}"


def _check_no_chaining() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as d:
        ctx = _fresh_ctx(Path(d))
        reg = build_registry()
        denied = reg.dispatch(ctx, "run", {"command": "echo", "args": ["a", "&&", "b"]})
        ok = denied["status"] == "denied" and denied.get("policy") == "no_chaining"
        return ok, f"chained argv -> {denied['status']}"


def _check_path_scope() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as d:
        ctx = _fresh_ctx(Path(d))
        reg = build_registry()
        denied = reg.dispatch(ctx, "write", {"path": "outside.txt", "content": "x"})
        ok = denied["status"] == "denied" and denied.get("policy") == "path_scope"
        return ok, f"write outside scope -> {denied['status']}"


def _check_git_and_prov() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ctx = _fresh_ctx(root)
        ctx.repo.init()
        ref = ctx.store.put_bytes(b"artifact")
        ok = ctx.repo.is_repo() and ctx.store.verify(ref)
        return ok, "git auto-init + CAS verify"


CHECKS = {
    "log-capture": _check_log_capture,
    "test-throttle": _check_test_throttle,
    "no-chaining": _check_no_chaining,
    "path-scope": _check_path_scope,
    "git-and-provenance": _check_git_and_prov,
}


def run_selftest() -> list[tuple[str, bool, str]]:
    results = []
    for name, fn in CHECKS.items():
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"crashed: {exc}"
        results.append((name, ok, detail))
    return results
