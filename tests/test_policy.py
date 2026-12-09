from harness.hooks import Event


def test_chained_argv_is_denied(ctx):
    d = ctx.bus.fire(
        Event.PRE_TOOL_USE,
        {"tool": "run", "tool_input": {"command": "make", "args": ["-j8", "&&", "echo", "hi"]}},
    )
    assert d.decision == "deny"
    assert d.policy == "no_chaining"


def test_shell_opt_in_allows_chaining(ctx):
    d = ctx.bus.fire(
        Event.PRE_TOOL_USE,
        {"tool": "run", "tool_input": {"command": "a && b", "shell": True}},
    )
    assert d.decision == "allow"


def test_write_outside_scope_is_denied(ctx):
    d = ctx.bus.fire(
        Event.PRE_TOOL_USE, {"tool": "write", "tool_input": {"path": "outside.txt"}}
    )
    assert d.decision == "deny"
    assert d.policy == "path_scope"


def test_write_inside_scope_is_allowed(ctx):
    d = ctx.bus.fire(
        Event.PRE_TOOL_USE, {"tool": "write", "tool_input": {"path": "src/x.txt"}}
    )
    assert d.decision == "allow"
