"""Built-in enforcement policies, registered onto the hook bus.

These are deliberately few. Each encodes a rule the model reliably ignores when
it is only written in a prompt.
"""

from __future__ import annotations

from pathlib import Path

from .config import Settings
from .hooks import Decision, Event, HookBus

_SHELL_OPS = ("&&", "||", ";", "|", ">", "<", "&", "$(", "`")


def _looks_chained(text: str) -> bool:
    return any(op in text for op in _SHELL_OPS)


def _resolve(path: str, root: Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (root / p)


def _within(target: Path, roots: list[Path]) -> bool:
    target = target.resolve()
    for root in roots:
        try:
            target.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def make_no_chaining(settings: Settings):
    def hook(payload: dict) -> Decision | None:
        if payload.get("tool") != "run":
            return None
        inp = payload.get("tool_input") or {}
        if inp.get("shell"):
            return None
        parts = [str(inp.get("command", "")), *[str(a) for a in inp.get("args", [])]]
        joined = " ".join(parts)
        if _looks_chained(joined):
            return Decision(
                decision="deny",
                policy="no_chaining",
                reason=f"shell operators found in argv: {joined!r}",
                hint="pass argv as separate items, or set shell=true for a shell string",
            )
        return None

    return hook


def make_path_scope(settings: Settings, root: Path):
    write_roots = settings.write_roots_abs(root)

    def hook(payload: dict) -> Decision | None:
        tool = payload.get("tool")
        inp = payload.get("tool_input") or {}
        raw = inp.get("path")
        if not raw:
            return None
        target = _resolve(str(raw), root)
        if tool in ("write", "edit") and not _within(target, write_roots):
            return Decision(
                decision="deny",
                policy="path_scope",
                reason=f"{target} is outside write_roots",
                hint=f"write_roots={[str(p) for p in write_roots]}",
            )
        return None

    return hook


def install_default_policies(bus: HookBus, settings: Settings, root: Path) -> None:
    if settings.policy.no_chaining:
        bus.register(Event.PRE_TOOL_USE, make_no_chaining(settings), name="no_chaining")
    bus.register(Event.PRE_TOOL_USE, make_path_scope(settings, root), name="path_scope")
