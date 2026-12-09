"""Tool protocol + registry. Tool calls always pass through the hook bus."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..context import Context
from ..hooks import Event

ToolFn = Callable[[Context, dict[str, Any]], Any]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: ToolFn

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class Registry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.openai_schema() for t in self._tools.values()]

    def dispatch(self, ctx: Context, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in self._tools:
            return {"status": "error", "error": f"unknown tool {name!r}"}
        payload = {"tool": name, "tool_input": dict(args or {})}
        decision = ctx.bus.fire(Event.PRE_TOOL_USE, payload)
        if decision.decision == "deny":
            ctx.trace.emit(
                "tool_denied", tool=name, policy=decision.policy, reason=decision.reason
            )
            return {
                "status": "denied",
                "policy": decision.policy,
                "reason": decision.reason,
                "hint": decision.hint,
            }
        tool_input = decision.updated_input or args or {}
        try:
            result = self._tools[name].fn(ctx, tool_input)
        except Exception as exc:  # noqa: BLE001 - surfaced to the model
            ctx.bus.fire(Event.POST_TOOL_FAILURE, {"tool": name, "error": str(exc)})
            ctx.trace.emit("tool_error", tool=name, error=str(exc))
            return {"status": "error", "error": str(exc)}
        ctx.bus.fire(Event.POST_TOOL_USE, {"tool": name, "result": result})
        ctx.trace.emit("tool_ok", tool=name)
        return {"status": "ok", "result": result}


def schema(
    properties: dict[str, Any], required: list[str] | None = None
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }
