"""Thin agent loop following Agent-Computer-Interface principles.

Tool calls go through the hook bus; the model is not trusted to self-enforce.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..context import Context
from ..hooks import Event
from ..tools import Registry
from .client import LLMClient

SYSTEM_PROMPT = """\
You are the SRW research harness agent. You develop and use SRW (Synchrotron
Radiation Workshop) and do physical-optics research.

Enforced rules (the harness, not you, guarantees these):
- Use the `run` tool with argv; do NOT chain commands with && ; | > (unless you
  set shell=true). One program per call.
- Run tests only via `run_tests`; it is cached by input hash and will refuse a
  re-run when nothing changed. Pass force=true only when justified.
- Every `run` writes a full log to disk; you receive a short tail plus a
  log_path. Inspect more with `run_log` (grep/tail) instead of re-running.
- Do not claim success without an executed artifact. Prefer evidence over
  assertion.

Work incrementally: read, make a small change, run the narrowest thing that
proves it, then continue.
"""


@dataclass
class Turn:
    role: str
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)


@dataclass
class LoopResult:
    final_text: str
    turns: int
    tool_calls: int
    stopped_by: str


class AgentLoop:
    def __init__(
        self,
        ctx: Context,
        client: LLMClient,
        registry: Registry,
        *,
        system_prompt: str = SYSTEM_PROMPT,
        max_turns: int | None = None,
    ) -> None:
        self.ctx = ctx
        self.client = client
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_turns = max_turns or ctx.settings.budget.max_turns
        self.messages: list[dict] = [{"role": "system", "content": system_prompt}]

    def _dispatch(self, call: dict) -> str:
        fn = call.get("function", {})
        name = fn.get("name", "")
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        result = self.registry.dispatch(self.ctx, name, args)
        return json.dumps(result, default=str)[:8000]

    def run(self, task: str) -> LoopResult:
        self.ctx.trace.emit("task", task=task)
        self.messages.append({"role": "user", "content": task})
        tool_calls = 0
        for turn in range(1, self.max_turns + 1):
            message = self.client.chat(self.messages, tools=self.registry.schemas())
            self.messages.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                stop = self.ctx.bus.fire(Event.STOP, {"turn": turn})
                if stop.decision == "deny" and turn < self.max_turns:
                    self.messages.append({"role": "user", "content": stop.reason})
                    continue
                return LoopResult(message.get("content") or "", turn, tool_calls, "done")
            for call in calls:
                tool_calls += 1
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "content": self._dispatch(call),
                    }
                )
        return LoopResult("", self.max_turns, tool_calls, "max_turns")
