"""Filesystem tools: read, write, edit, grep."""

from __future__ import annotations

import re
from pathlib import Path

from ..context import Context
from .base import Tool, schema

_MAX_READ = 2000


def _abs(ctx: Context, path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (ctx.root / p)


def read(ctx: Context, args: dict) -> str:
    path = _abs(ctx, args["path"])
    if not path.is_file():
        return f"(no such file: {path})"
    lines = path.read_text(errors="replace").splitlines()
    start = int(args.get("start") or 1)
    limit = int(args.get("limit") or _MAX_READ)
    chunk = lines[start - 1 : start - 1 + limit]
    numbered = [f"{start + i:>5}  {ln}" for i, ln in enumerate(chunk)]
    header = f"# {path}  ({len(lines)} lines)\n"
    return header + "\n".join(numbered)


def write(ctx: Context, args: dict) -> str:
    path = _abs(ctx, args["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    content = args.get("content", "")
    path.write_text(content)
    return f"wrote {len(content)} bytes to {path}"


def edit(ctx: Context, args: dict) -> str:
    path = _abs(ctx, args["path"])
    old = args["old"]
    new = args["new"]
    replace_all = bool(args.get("replace_all"))
    text = path.read_text()
    count = text.count(old)
    if count == 0:
        return f"(no match for old string in {path})"
    if count > 1 and not replace_all:
        return f"(old string occurs {count}x in {path}; set replace_all=true)"
    path.write_text(text.replace(old, new))
    return f"edited {path} ({count if replace_all else 1} replacement(s))"


def grep(ctx: Context, args: dict) -> str:
    pattern = args["pattern"]
    base = _abs(ctx, args.get("path") or ".")
    include = args.get("include") or "*"
    literal = bool(args.get("literal"))
    limit = int(args.get("limit") or 100)
    rx = re.compile(re.escape(pattern) if literal else pattern)
    files = [base] if base.is_file() else sorted(base.rglob(include))
    out: list[str] = []
    for f in files:
        if not f.is_file() or ".git" in f.parts:
            continue
        try:
            for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                if rx.search(line):
                    out.append(f"{f.relative_to(ctx.root)}:{i}: {line}")
                    if len(out) >= limit:
                        break
        except (OSError, UnicodeError):
            continue
        if len(out) >= limit:
            break
    return "\n".join(out) if out else f"(no matches for {pattern!r})"


def register(reg) -> None:
    reg.register(
        Tool(
            "read",
            "Read a text file with line numbers.",
            schema(
                {
                    "path": {"type": "string"},
                    "start": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                ["path"],
            ),
            read,
        )
    )
    reg.register(
        Tool(
            "write",
            "Write (create/overwrite) a file.",
            schema({"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
            write,
        )
    )
    reg.register(
        Tool(
            "edit",
            "Replace an exact string in a file. Fails unless unique unless replace_all.",
            schema(
                {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                ["path", "old", "new"],
            ),
            edit,
        )
    )
    reg.register(
        Tool(
            "grep",
            "Search file contents by regex.",
            schema(
                {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "include": {"type": "string"},
                    "literal": {"type": "boolean"},
                    "limit": {"type": "integer"},
                },
                ["pattern"],
            ),
            grep,
        )
    )
