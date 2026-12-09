"""Environment manager: select (and optionally create) the interpreter.

mamba/micromamba preferred; venv fallback; ``system`` uses the running Python.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import Settings


@dataclass
class EnvInfo:
    manager: str
    prefix: Path
    python: str
    exists: bool


def _prefix(settings: Settings, root: Path) -> Path:
    p = Path(settings.env.prefix).expanduser()
    return p if p.is_absolute() else (root / p)


def resolve(settings: Settings, root: Path) -> EnvInfo:
    """Return the interpreter the harness should use. Never creates anything."""
    if settings.env.python:
        return EnvInfo("explicit", Path(settings.env.python).parent.parent,
                       settings.env.python, Path(settings.env.python).exists())
    prefix = _prefix(settings, root)
    candidate = prefix / "bin" / "python"
    if candidate.exists():
        return EnvInfo(settings.env.manager, prefix, str(candidate), True)
    return EnvInfo(settings.env.manager, prefix, sys.executable, False)


def create(settings: Settings, root: Path, *, packages: list[str] | None = None) -> EnvInfo:
    """Create the configured environment if missing (micromamba/mamba only)."""
    info = resolve(settings, root)
    if info.exists:
        return info
    manager = settings.env.manager
    if manager in ("micromamba", "mamba"):
        exe = shutil.which(manager) or shutil.which("micromamba")
        if not exe:
            raise RuntimeError(f"{manager} not found on PATH")
        pkgs = packages or ["python=3.12", "pip", "pydantic", "pydantic-settings", "httpx", "rich", "pytest"]
        cmd = [exe, "create", "-y", "-p", str(info.prefix), "-c", "conda-forge", *pkgs]
        subprocess.run(cmd, check=True)
        return resolve(settings, root)
    if manager == "venv":
        subprocess.run([sys.executable, "-m", "venv", str(info.prefix)], check=True)
        return resolve(settings, root)
    return info
