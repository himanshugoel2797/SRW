"""Log inspection helpers. Logs are never lost; the model only ever sees a view."""

from __future__ import annotations

from pathlib import Path


def _read(path: str | Path, *, head: int | None = None, tail: int | None = None) -> str:
    path = Path(path)
    if not path.exists():
        return f"(missing log: {path})"
    lines = path.read_text(errors="replace").splitlines()
    if head is not None:
        return "\n".join(lines[:head])
    if tail is not None:
        return "\n".join(lines[-tail:])
    return "\n".join(lines)


def read_tail(path: str | Path, lines: int = 60) -> str:
    return _read(path, tail=max(lines, 1))


def read_head(path: str | Path, lines: int = 60) -> str:
    return _read(path, head=max(lines, 1))


def read_log(
    path: str | Path,
    *,
    grep: str | None = None,
    tail: int | None = None,
    head: int | None = None,
) -> str:
    """Read a log, optionally filtering and bounding it."""
    path = Path(path)
    if not path.exists():
        return f"(missing log: {path})"
    text = _read(path, head=head, tail=tail)
    if grep:
        matched = [ln for ln in text.splitlines() if grep in ln]
        return "\n".join(matched) if matched else f"(no lines matching {grep!r})"
    return text
