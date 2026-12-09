"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import load_settings
from .context import Context
from .env import resolve
from .vcs import GitRepo


def _cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    GitRepo(root).init()
    print(f"initialised project at {root}")
    return 0


def _cmd_env(args: argparse.Namespace) -> int:
    settings, cfg = load_settings(args.config)
    info = resolve(settings, settings.root(cfg))
    print(f"config:   {cfg or '(defaults)'}")
    print(f"manager:  {info.manager}")
    print(f"prefix:   {info.prefix}")
    print(f"python:   {info.python}")
    print(f"exists:   {info.exists}")
    return 0 if info.exists else 1


def _cmd_policy(args: argparse.Namespace) -> int:
    settings, _ = load_settings(args.config)
    print(settings.policy.model_dump_json(indent=2))
    return 0


def _cmd_hooks(args: argparse.Namespace) -> int:
    ctx = Context.build(*_load(args))
    for event in ctx.bus._hooks:
        print(f"{event.value}: {', '.join(ctx.bus.hooks_for(event))}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from .llm import AgentLoop, LLMClient
    from .tools import build_registry

    ctx = Context.build(*_load(args))
    ctx.repo.init()
    client = LLMClient(ctx.settings.llm)
    loop = AgentLoop(ctx, client, build_registry())
    result = loop.run(args.task)
    print(result.final_text or f"[stopped: {result.stopped_by}]")
    print(
        f"\n[{result.turns} turns, {result.tool_calls} tool calls, "
        f"trace: {ctx.trace.path}]",
        file=sys.stderr,
    )
    return 0


def _cmd_trace(args: argparse.Namespace) -> int:
    ctx = Context.build(*_load(args))
    for record in ctx.trace.read():
        print(record)
    return 0


def _cmd_selftest(args: argparse.Namespace) -> int:
    from .selftest import run_selftest

    results = run_selftest()
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return 0 if all(ok for _, ok, _ in results) else 1


def _load(args: argparse.Namespace):
    return load_settings(getattr(args, "config", None))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness", description="SRW research harness")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-c", "--config", default=None, help="path to config.toml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="initialise a project (git)")
    p.add_argument("path", nargs="?", default=".")
    p.set_defaults(fn=_cmd_init)

    sub.add_parser("env", help="show resolved environment").set_defaults(fn=_cmd_env)
    sub.add_parser("policy", help="show effective policy").set_defaults(fn=_cmd_policy)
    sub.add_parser("hooks", help="list installed hooks").set_defaults(fn=_cmd_hooks)
    sub.add_parser("trace", help="dump the audit trace").set_defaults(fn=_cmd_trace)
    sub.add_parser("selftest", help="self-eval: prove the enforcement holds").set_defaults(
        fn=_cmd_selftest
    )

    p = sub.add_parser("run", help="run a task with the agent")
    p.add_argument("task")
    p.set_defaults(fn=_cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
