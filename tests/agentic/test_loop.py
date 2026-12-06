from llmbench.agentic.envs import Dateien
from llmbench.agentic.loop import run_episode
from llmbench.ollama.client import ChatResult
from llmbench.tasks.base import Item


def item(system=None):
    return Item(
        id="agentic/t/1",
        area="agentic",
        subtype="t",
        prompt="Mach was",
        scorer="end_state",
        spec={"expected": {}},
        reference="",
        system=system,
    )


def tc(name, args):
    return {"function": {"name": name, "arguments": args}}


class Fake:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, model, messages, *, options, think, tools=None, **kw):
        self.calls.append({"n": len(messages), "tools": tools, "options": options, "think": think})
        r = self.replies.pop(0)
        return r


def res(content="", calls=None, **kw):
    return ChatResult(
        content=content, thinking="", tool_calls=calls or [], done_reason="stop", **kw
    )


def test_loop_tool_messages_and_timing():
    env = Dateien({"dateien": {"/a": "x"}})
    c = Fake(
        [
            res(
                "",
                [tc("lesen", {"pfad": "/a"}), tc("loeschen", {"pfad": "/a"})],
                prompt_eval_count=10,
                prompt_eval_duration_ns=100,
                eval_count=5,
                eval_duration_ns=50,
                load_duration_ns=7,
                wall_total_ns=3,
                ttft_wall_ns=1,
            ),
            res(
                "Erledigt.",
                prompt_eval_count=20,
                prompt_eval_duration_ns=200,
                eval_count=6,
                eval_duration_ns=60,
                load_duration_ns=0,
                wall_total_ns=4,
                ttft_wall_ns=2,
            ),
        ]
    )
    ep = run_episode(c, "m", item("sys"), env, {"k": 1}, False)
    assert ep.stopped_reason == "final" and ep.steps == 2 and ep.final_content == "Erledigt."
    roles = [m["role"] for m in ep.messages]
    assert roles == ["system", "user", "assistant", "tool", "tool", "assistant"]
    assert ep.messages[2]["tool_calls"][0] == tc("lesen", {"pfad": "/a"})
    assert ep.messages[3] == {"role": "tool", "content": '{"inhalt": "x"}', "tool_name": "lesen"}
    assert env.state["dateien"] == {}
    assert [t["name"] for t in ep.tool_calls_made] == ["lesen", "loeschen"]
    t = ep.total
    assert (t.prompt_eval_count, t.prompt_eval_duration_ns) == (30, 300)
    assert (t.eval_count, t.eval_duration_ns) == (11, 110)
    assert t.load_duration_ns == 7 and t.wall_total_ns == 7 and t.ttft_wall_ns == 1
    assert c.calls[0]["tools"] == env.tools() and c.calls[0]["options"] == {"k": 1}


def test_loop_max_steps():
    env = Dateien({"dateien": {}})
    c = Fake([res("", [tc("auflisten", {"ordner": "/"})]) for _ in range(5)])
    ep = run_episode(c, "m", item(), env, {}, None, max_steps=3)
    assert ep.stopped_reason == "max_steps" and ep.steps == 3 and len(c.calls) == 3
    assert len(ep.tool_calls_made) == 3 and ep.messages[-1]["role"] == "tool"


def test_loop_string_arguments_and_errors():
    env = Dateien({"dateien": {"/a": "x"}})
    c = Fake(
        [
            res(
                "",
                [
                    tc("loeschen", '{"pfad": "/a"}'),
                    tc("loeschen", "{kaputt"),
                    tc("loeschen", "[1]"),
                ],
            ),
            res("fertig"),
        ]
    )
    ep = run_episode(c, "m", item(), env, {}, None)
    assert env.state["dateien"] == {}
    tools = [m for m in ep.messages if m["role"] == "tool"]
    assert '"ok"' in tools[0]["content"]
    assert "fehler" in tools[1]["content"] and "JSON" in tools[1]["content"]
    assert "Objekt" in tools[2]["content"]
    assert ep.messages[1]["tool_calls"][0]["function"]["arguments"] == {"pfad": "/a"}


def test_loop_unknown_tool_and_retry():
    env = Dateien({"dateien": {"/a": "x"}}, fail_once={"loeschen": "mist"})
    c = Fake(
        [
            res("", [tc("loeschen", {"pfad": "/a"})]),
            res("", [tc("loeschen", {"pfad": "/a"}), tc("nix", {})]),
            res("ok"),
        ]
    )
    ep = run_episode(c, "m", item(), env, {}, None)
    assert env.state["dateien"] == {}
    assert "mist" in ep.tool_calls_made[0]["result"]
    assert "Unbekanntes" in ep.tool_calls_made[2]["result"]
