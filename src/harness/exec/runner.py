"""Process execution: guaranteed full-log capture, argv (no shell) by default."""

from __future__ import annotations

import os
import shlex
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .logs import read_tail


@dataclass
class RunResult:
    exit_code: int
    timed_out: bool
    log_path: Path
    tail: str
    duration_s: float

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def as_dict(self) -> dict:
        return {
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "log_path": str(self.log_path),
            "duration_s": round(self.duration_s, 3),
            "tail": self.tail,
        }


def run(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    log_path: str | Path | None = None,
    log_dir: str | Path | None = None,
    preview_lines: int = 60,
    stdin: bytes | None = None,
) -> RunResult:
    """Execute one program. stdout+stderr are written to a log file in full;
    the caller gets a bounded tail plus the exit code and log path.
    """
    argv = [str(a) for a in argv]
    if log_path is None:
        directory = Path(log_dir or ".runs/logs")
        log_path = directory / f"{uuid.uuid4().hex}.log"
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    full_env = {**os.environ, **(env or {})}
    start = time.time()
    timed_out = False
    with log_path.open("wb") as fh:
        fh.write(("$ " + " ".join(shlex.quote(a) for a in argv) + "\n").encode())
        fh.flush()
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(cwd) if cwd else None,
                env=full_env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            )
        except FileNotFoundError:
            fh.write(f"harness: program not found: {argv[0]!r}\n".encode())
            return RunResult(127, False, log_path, read_tail(log_path, preview_lines), 0.0)

        try:
            proc.communicate(input=stdin, timeout=timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            code = 124
            timed_out = True

    duration = time.time() - start
    return RunResult(code, timed_out, log_path, read_tail(log_path, preview_lines), duration)
