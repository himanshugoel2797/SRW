from harness.tools import build_registry


def test_write_then_read(ctx):
    reg = build_registry()
    assert reg.dispatch(ctx, "write", {"path": "src/a.txt", "content": "hi"})["status"] == "ok"
    out = reg.dispatch(ctx, "read", {"path": "src/a.txt"})
    assert out["status"] == "ok"
    assert "hi" in out["result"]


def test_run_denied_when_chained(ctx):
    reg = build_registry()
    out = reg.dispatch(ctx, "run", {"command": "echo", "args": ["a", "&&", "b"]})
    assert out["status"] == "denied"
    assert out["policy"] == "no_chaining"


def test_run_ok_and_logged(ctx):
    reg = build_registry()
    out = reg.dispatch(ctx, "run", {"command": "echo", "args": ["hello"]})
    assert out["status"] == "ok"
    assert out["result"]["exit_code"] == 0
    assert "hello" in out["result"]["tail"]


def test_edit_unique_enforced(ctx):
    reg = build_registry()
    reg.dispatch(ctx, "write", {"path": "src/e.txt", "content": "a a"})
    dup = reg.dispatch(ctx, "edit", {"path": "src/e.txt", "old": "a", "new": "b"})
    assert "occurs 2x" in dup["result"]
    ok = reg.dispatch(ctx, "edit", {"path": "src/e.txt", "old": "a", "new": "b", "replace_all": True})
    assert "edited" in ok["result"]
