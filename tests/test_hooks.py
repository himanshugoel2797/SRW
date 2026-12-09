import pytest

from harness.hooks import Decision, Event, HookBus


def test_deny_wins_and_short_circuits():
    bus = HookBus()
    calls = []

    def allow(p):
        calls.append("a")
        return Decision(decision="allow")

    def deny(p):
        calls.append("d")
        return Decision(decision="deny", reason="nope")

    def after(p):
        calls.append("z")
        return Decision(decision="allow")

    bus.register(Event.PRE_TOOL_USE, allow)
    bus.register(Event.PRE_TOOL_USE, deny)
    bus.register(Event.PRE_TOOL_USE, after)
    result = bus.fire(Event.PRE_TOOL_USE, {"tool": "x"})
    assert result.decision == "deny"
    assert calls == ["a", "d"]  # stopped after deny


def test_transform_accumulates():
    bus = HookBus()

    def transform(p):
        return Decision(decision="transform", updated_input={"b": 2})

    bus.register(Event.PRE_TOOL_USE, transform)
    result = bus.fire(Event.PRE_TOOL_USE, {"tool": "x", "tool_input": {"a": 1}})
    assert result.updated_input == {"a": 1, "b": 2}


def test_fail_closed_on_crash():
    bus = HookBus(fail_closed=True)

    def boom(p):
        raise RuntimeError("kaboom")

    bus.register(Event.PRE_TOOL_USE, boom)
    assert bus.fire(Event.PRE_TOOL_USE, {"tool": "x"}).decision == "deny"


def test_fail_open_when_not_fail_closed():
    bus = HookBus(fail_closed=False)

    def boom(p):
        raise RuntimeError("kaboom")

    bus.register(Event.PRE_TOOL_USE, boom)
    assert bus.fire(Event.PRE_TOOL_USE, {"tool": "x"}).decision == "allow"
