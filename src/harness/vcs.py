"""Git layer: auto-init, checkpointing, and a cheap tree hash for cache keys."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

DEFAULT_GITIGNORE = """\
__pycache__/
*.py[cod]
.pytest_cache/
.testcache/
.runs/
logs/
runs/
artifacts/
.env/
.venv/
"""


class GitRepo:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def _git(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=self.root,
            capture_output=True,
            text=True,
        )

    def is_repo(self) -> bool:
        return (self.root / ".git").exists()

    def init(self, *, initial_commit: bool = True) -> None:
        if self.is_repo():
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self._git("init", "-q")
        self._git("config", "user.email", "harness@local")
        self._git("config", "user.name", "srw-harness")
        ignore = self.root / ".gitignore"
        if not ignore.exists():
            ignore.write_text(DEFAULT_GITIGNORE)
        if initial_commit:
            self.commit("chore: initialise project (srw-harness)")

    def status(self) -> str:
        return self._git("status", "--porcelain").stdout

    def is_clean(self) -> bool:
        return self.status().strip() == ""

    def head(self) -> str:
        res = self._git("rev-parse", "HEAD")
        return res.stdout.strip() if res.returncode == 0 else ""

    def commit(self, message: str, *, add_all: bool = True) -> str:
        if add_all:
            self._git("add", "-A")
        self._git("commit", "-q", "-m", message)
        return self.head()

    def diff(self) -> str:
        return self._git("diff", "HEAD").stdout

    _SKIP_DIRS = {
        ".git",
        "__pycache__",
        ".runs",
        ".testcache",
        ".cas",
        ".env",
        ".venv",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "htmlcov",
    }

    def _iter_files(self, paths: list[str] | None) -> list[Path]:
        targets = [self.root / p for p in paths] if paths else [self.root]
        files: list[Path] = []
        for target in targets:
            if target.is_file():
                files.append(target)
            elif target.is_dir():
                for child in target.rglob("*"):
                    if any(part in self._SKIP_DIRS for part in child.parts):
                        continue
                    if child.is_file():
                        files.append(child)
        return files

    def tree_hash(self, paths: list[str] | None = None) -> str:
        """Deterministic hash of the working tree content for the given paths."""
        h = hashlib.blake2b(digest_size=32)
        h.update(self.head().encode())
        for f in sorted(self._iter_files(paths)):
            h.update(str(f.relative_to(self.root)).encode())
            h.update(hashlib.sha256(f.read_bytes()).digest())
        return h.hexdigest()
