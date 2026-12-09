"""Execution tools: run a program, inspect a log, run python."""

from __future__ import annotations

from .. import exec as exec_mod
from ..context import Context
from .base import Tool, schema


def run(ctx: Context, args: dict) -> dict:
    command = str(args["command"])
    if args.get("shell"):
        res = exec_mod.run_shell(
            command,
            cwd=args.get("cwd") or ctx.root,
            timeout=args.get("timeout_s"),
            log_dir=ctx.log_dir,
            preview_lines=ctx.preview_lines,
        )
    else:
        argv = [command, *[str(a) for a in args.get("args", [])]]
        res = exec_mod.run(
            argv,
            cwd=args.get("cwd") or ctx.root,
            timeout=args.get("timeout_s"),
            log_dir=ctx.log_dir,
            preview_lines=ctx.preview_lines,
        )
    return res.as_dict()


def run_log(ctx: Context, args: dict) -> str:
    return exec_mod.read_log(
        args["path"],
        grep=args.get("grep"),
        tail=args.get("tail"),
        head=args.get("head"),
    )


def run_python(ctx: Context, args: dict) -> dict:
    code = args["code"]
    script = ctx.run_dir / f"inline_{abs(hash(code)) % 10**8}.py"
    script.write_text(code)
    res = exec_mod.run(
        [ctx.python, str(script)],
        cwd=args.get("cwd") or ctx.root,
        timeout=args.get("timeout_s"),
        log_dir=ctx.log_dir,
        preview_lines=ctx.preview_lines,
    )
    return res.as_dict()


def register(reg) -> None:
    reg.register(
        Tool(
            "run",
            "Run one program (argv, no shell). Set shell=true to run a shell string.",
            schema(
                {
                    "command": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "cwd": {"type": "string"},
                    "timeout_s": {"type": "number"},
                    "shell": {"type": "boolean"},
                },
                ["command"],
            ),
            run,
        )
    )
    reg.register(
        Tool(
            "run_log",
            "Read a captured log file (grep/tail/head) without re-running.",
            schema(
                {
                    "path": {"type": "string"},
                    "grep": {"type": "string"},
                    "tail": {"type": "integer"},
                    "head": {"type": "integer"},
                },
                ["path"],
            ),
            run_log,
        )
    )
    reg.register(
        Tool(
            "python",
            "Run a snippet of Python with the harness interpreter.",
            schema(
                {
                    "code": {"type": "string"},
                    "cwd": {"type": "string"},
                    "timeout_s": {"type": "number"},
                },
                ["code"],
            ),
            run_python,
        )
    )
