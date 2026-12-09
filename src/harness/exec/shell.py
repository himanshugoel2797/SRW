"""Explicit shell escape hatch. Uses ``bash -o pipefail`` so the exit code is real."""

from __future__ import annotations

from pathlib import Path

from .runner import RunResult, run


def run_shell(
    command: str,
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    log_dir: str | Path | None = None,
    preview_lines: int = 60,
) -> RunResult:
    return run(
        ["bash", "-o", "pipefail", "-c", command],
        cwd=cwd,
        env=env,
        timeout=timeout,
        log_dir=log_dir,
        preview_lines=preview_lines,
    )
