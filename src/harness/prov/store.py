"""Content-addressed store (sha256, verify-on-read)."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path


class ContentStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        return self.root / "sha256" / digest[:2] / digest[2:4] / digest

    @staticmethod
    def _digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def put_bytes(self, data: bytes) -> str:
        digest = self._digest(data)
        dest = self._path(digest)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        return f"sha256:{digest}"

    def put_file(self, path: str | Path) -> tuple[str, int]:
        path = Path(path)
        data = path.read_bytes()
        return self.put_bytes(data), len(data)

    def get(self, ref: str, dest: str | Path | None = None) -> Path:
        digest = ref.split(":", 1)[1] if ref.startswith("sha256:") else ref
        src = self._path(digest)
        if not src.exists():
            raise FileNotFoundError(f"not in store: {ref}")
        if dest is None:
            return src
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        return dest

    def exists(self, ref: str) -> bool:
        digest = ref.split(":", 1)[1] if ref.startswith("sha256:") else ref
        return self._path(digest).exists()

    def verify(self, ref: str) -> bool:
        digest = ref.split(":", 1)[1] if ref.startswith("sha256:") else ref
        src = self._path(digest)
        if not src.exists():
            return False
        return self._digest(src.read_bytes()) == digest
