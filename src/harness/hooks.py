"""Lifecycle hook bus — the enforcement primitive.

Prompts are advisory; hooks are executed by the harness every time. If emphasis
alone does not make the model behave, the rule belongs here.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Event(str, Enum):
    SESSION_START = "SessionStart"
    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    POST_TOOL_FAILURE = "PostToolUseFailure"
    STOP = "Stop"
    SUBAGENT_START = "SubagentStart"
    SUBAGENT_STOP = "SubagentStop"


class Decision(BaseModel):
    """A hook's verdict on an action.

    ``decision`` is one of ``allow | deny | ask | transform``. ``deny`` always
    wins; ``ask`` beats ``transform`` beats ``allow``.
    """

    decision: str = "allow"
    reason: str = ""
    hint: str = ""
    policy: str = ""
    updated_input: dict[str, Any] | None = None


Hook = Callable[[dict[str, Any]], "Decision | dict[str, Any] | None"]

_RANK = {"allow": 0, "transform": 1, "ask": 2, "deny": 3}


class HookBus:
    def __init__(self, fail_closed: bool = False) -> None:
        self._hooks: dict[Event, list[tuple[str, Hook]]] = defaultdict(list)
        self.fail_closed = fail_closed
        self.audit: list[dict[str, Any]] = []

    def register(self, event: Event, fn: Hook, name: str | None = None) -> None:
        self._hooks[event].append((name or getattr(fn, "__name__", "hook"), fn))

    def hooks_for(self, event: Event) -> list[str]:
        return [name for name, _ in self._hooks.get(event, [])]

    def fire(self, event: Event, payload: dict[str, Any]) -> Decision:
        """Run all hooks for an event and merge their verdicts."""
        payload = dict(payload)
        tool_input = dict(payload.get("tool_input") or {})
        result = Decision()
        for name, fn in self._hooks.get(event, []):
            try:
                raw = fn(payload)
            except Exception as exc:  # noqa: BLE001 - hooks must never crash the loop
                if self.fail_closed:
                    raw = Decision(
                        decision="deny",
                        policy=name,
                        reason=f"hook {name!r} crashed: {exc}",
                        hint="fix the hook or set policy.fail_closed=false",
                    )
                else:
                    raw = Decision()
            decision = raw if isinstance(raw, Decision) else Decision(**(raw or {}))
            if decision.updated_input:
                tool_input.update(decision.updated_input)
            if _RANK.get(decision.decision, 0) > _RANK.get(result.decision, 0):
                result = decision
            if decision.decision == "deny":
                break
        if tool_input and tool_input != (payload.get("tool_input") or {}):
            result.updated_input = tool_input
        self.audit.append(
            {
                "ts": time.time(),
                "event": event.value,
                "tool": payload.get("tool"),
                "decision": result.decision,
                "policy": result.policy,
                "reason": result.reason,
            }
        )
        return result
