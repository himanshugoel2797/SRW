import json

from harness.llm.loop import AgentLoop
from harness.tools import build_registry


class FakeClient:
    def __init__(self, script):
        self.script = list(script)

    def chat(self, messages, tools=None, model=None):
        return self.script.pop(0)


def test_loop_executes_tool_then_finishes(ctx):
    script = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "1",
                    "function": {
                        "name": "write",
                        "arguments": json.dumps({"path": "src/z.txt", "content": "z"}),
                    },
                }
            ],
        },
        {"role": "assistant", "content": "done"},
    ]
    loop = AgentLoop(ctx, FakeClient(script), build_registry())
    result = loop.run("write z")
    assert result.final_text == "done"
    assert result.tool_calls == 1
    assert (ctx.root / "src/z.txt").read_text() == "z"
