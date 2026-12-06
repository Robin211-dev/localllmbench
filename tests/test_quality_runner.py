import dataclasses
import json

import pytest

from llmbench.config import Preset
from llmbench.ollama.client import ChatResult, OllamaError
from llmbench.runner import summary
from llmbench.runner.quality import load_done, run_quality
from llmbench.tasks.base import Item

PRESET = Preset(num_ctx=2048, num_predict=64, temperature=0, seed=3, think=False)


def mk(i: int, spec=None, area="extraction", system=None) -> Item:
    return Item(
        id=f"{area}/t/{i}",
        area=area,
        subtype="t",
        prompt=f"Frage {i}",
        scorer="exact",
        spec=spec if spec is not None else {"targets": [str(i)]},
        reference=f"Antwort: {i}",
        system=system,
    )


class FakeClient:
    def __init__(self, fail_on=(), reply=None):
        self.calls = []
        self.unloads = []
        self.fail_on = set(fail_on)
        self.reply = reply

    def unload(self, model):
        self.unloads.append(model)

    def chat(self, model, messages, *, options, think, tools=None, **kw):
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "options": options,
                "think": think,
                "tools": tools,
            }
        )
        text = messages[-1]["content"]
        if text in self.fail_on:
            raise OllamaError("kaputt")
        if self.reply is not None:
            content = self.reply(text)
        else:
            content = "Antwort: " + text.split()[-1] if text.startswith("Frage") else "Hallo"
        return ChatResult(
            content=content,
            thinking="",
            done_reason="stop",
            eval_count=10,
            eval_duration_ns=10**9,
            wall_total_ns=5,
            ttft_wall_ns=2,
        )


def read(p):
    return [json.loads(x) for x in (p / "results.jsonl").read_text().splitlines()]


def test_basic_run_and_fields(tmp_path):
    c = FakeClient()
    seen = []
    items = [mk(1, system="sys"), mk(2)]
    run_quality(c, ["m"], items, PRESET, tmp_path, on_result=seen.append)
    recs = read(tmp_path)
    assert recs[0]["phase"] == "warmup"
    assert [r["verdict"] for r in recs[1:]] == ["correct", "correct"]
    r = recs[1]
    for k in (
        "content_hash",
        "thinking",
        "tool_calls",
        "points",
        "detail",
        "extracted",
        "done_reason",
        "truncated",
        "ttft_wall_ns",
        "decode_tps",
        "eval_duration_ns",
    ):
        assert k in r
    assert r["truncated"] is False and r["extracted"] == "1"
    assert len(seen) == 3
    assert c.calls[1]["messages"][0] == {"role": "system", "content": "sys"}
    o = c.calls[1]["options"]
    assert o["num_ctx"] == 2048 and o["num_predict"] == 64 and o["seed"] == 3
    assert c.calls[1]["think"] is False
    assert c.unloads == ["m", "m"]


def test_written_immediately(tmp_path):
    class Boom(FakeClient):
        def chat(self, model, messages, **kw):
            if messages[-1]["content"] == "Frage 2":
                assert len(read(tmp_path)) == 2  # warmup + Item 1 bereits auf Platte
                raise KeyboardInterrupt
            return super().chat(model, messages, **kw)

    with pytest.raises(KeyboardInterrupt):
        run_quality(Boom(), ["m"], [mk(1), mk(2)], PRESET, tmp_path)
    assert len(read(tmp_path)) == 2


def test_task_error_not_model_error(tmp_path):
    run_quality(FakeClient(), ["m"], [mk(1, spec={})], PRESET, tmp_path)
    r = read(tmp_path)[1]
    assert r["verdict"] == "task_error"
    s = summary.summarize(read(tmp_path))["models"]["m"]["total"]
    assert s["task_error"] == 1 and s["accuracy"] is None


def test_error_continues_and_resume(tmp_path):
    items = [mk(1), mk(2), mk(3)]
    c = FakeClient(fail_on=["Frage 2"])
    run_quality(c, ["m"], items, PRESET, tmp_path)
    recs = read(tmp_path)
    assert [r["verdict"] for r in recs[1:]] == ["correct", "error", "correct"]
    assert "kaputt" in recs[2]["detail"]
    done = load_done(tmp_path / "results.jsonl")
    assert done == {("m", "extraction/t/1"), ("m", "extraction/t/3")}
    c2 = FakeClient()
    run_quality(c2, ["m"], items, PRESET, tmp_path, done=done)
    assert [x["messages"][-1]["content"] for x in c2.calls[1:]] == ["Frage 2"]
    s = summary.summarize(read(tmp_path))["models"]["m"]["total"]
    assert s["n"] == 3 and s["correct"] == 3 and s["error"] == 0  # letzter Datensatz gewinnt


def test_all_done_skips_model(tmp_path):
    c = FakeClient()
    run_quality(c, ["m"], [mk(1)], PRESET, tmp_path, done={("m", "extraction/t/1")})
    assert c.calls == [] and c.unloads == []


def test_truncated(tmp_path):
    class T(FakeClient):
        def chat(self, *a, **kw):
            return dataclasses.replace(super().chat(*a, **kw), done_reason="length")

    run_quality(T(), ["m"], [mk(1)], PRESET, tmp_path)
    assert read(tmp_path)[1]["truncated"] is True


def test_wilson_known_values():
    lo, hi = summary.wilson(8, 10)
    assert round(lo, 3) == 0.490 and round(hi, 3) == 0.943
    assert summary.wilson(0, 0) is None
    lo, hi = summary.wilson(10, 10)
    assert round(hi, 6) == 1.0 and round(lo, 3) == 0.722


def test_summary_groups_and_explorative(tmp_path):
    rec = lambda m, a, i, v, p, tr=False: {  # noqa: E731
        "model": m,
        "phase": "item",
        "item_id": f"{a}/{i}",
        "area": a,
        "verdict": v,
        "points": p,
        "truncated": tr,
        "decode_tps": 10.0 + i,
    }
    recs = [rec("m", "a", i, "correct", 1.0) for i in range(8)]
    recs += [rec("m", "a", 8, "wrong", 0.0, True), rec("m", "a", 9, "format_error", 0.0)]
    recs += [{"model": "m", "phase": "warmup"}]
    out = summary.summarize(recs)
    a = out["models"]["m"]["areas"]["a"]
    assert a["n"] == 10 and a["correct"] == 8 and a["accuracy"] == 0.8
    assert round(a["ci_low"], 3) == 0.490 and round(a["ci_high"], 3) == 0.943
    assert a["truncated_share"] == 0.1 and a["explorative"] is True
    assert a["mean_points"] == 0.8
    assert a["median_decode_tps"] == 14.5
    big = summary.summarize([rec("m", "a", i, "correct", 1.0) for i in range(50)])
    assert big["models"]["m"]["areas"]["a"]["explorative"] is False
    assert summary.render_table(out).row_count == 2


def _agent_item(fail_once=None, max_steps=8):
    from llmbench.agentic.envs import Dateien

    initial = {"dateien": {"/a.txt": "x"}}
    agent = {"env": "dateien", "initial_state": initial, "max_steps": max_steps}
    if fail_once:
        agent["fail_once"] = fail_once
    return Item(
        id="agentic/t/1",
        area="agentic",
        subtype="t",
        prompt="Lösche /a.txt",
        scorer="end_state",
        spec={"expected": {"dateien": {}}},
        reference="Erledigt.",
        tools=Dateien(initial).tools(),
        meta={"agent": agent},
    )


class AgentClient(FakeClient):
    def __init__(self, script):
        super().__init__()
        self.script = list(script)

    def chat(self, model, messages, *, options, think, tools=None, **kw):
        if messages[-1]["content"] == "Nenne kurz drei deutsche Städte.":
            return ChatResult(content="x", thinking="", done_reason="stop")
        self.calls.append({"n": len(messages), "tools": tools})
        calls = self.script.pop(0) if self.script else []
        return ChatResult(
            content="" if calls else "Erledigt.",
            thinking="",
            tool_calls=[{"function": {"name": n, "arguments": a}} for n, a in calls],
            done_reason="stop",
            prompt_eval_count=5,
            prompt_eval_duration_ns=10,
            eval_count=3,
            eval_duration_ns=30,
            wall_total_ns=1,
        )


def test_agent_item_end_state(tmp_path):
    c = AgentClient([[("loeschen", {"pfad": "/a.txt"})]])
    run_quality(c, ["m"], [_agent_item()], PRESET, tmp_path)
    r = read(tmp_path)[1]
    assert r["verdict"] == "correct" and r["points"] == 1.0
    assert r["steps"] == 2 and r["stopped_reason"] == "final"
    assert r["tool_calls_made"][0]["name"] == "loeschen"
    assert r["eval_count"] == 6 and r["eval_duration_ns"] == 60
    assert json.loads(r["verlauf"])[0]["role"] == "user" and len(r["verlauf"]) <= 20000
    assert c.calls[0]["tools"]


def test_agent_item_wrong_and_retry(tmp_path):
    c = AgentClient([[("auflisten", {"ordner": "/"})]])
    run_quality(c, ["m"], [_agent_item()], PRESET, tmp_path)
    assert read(tmp_path)[1]["verdict"] == "wrong"
    out = tmp_path / "b"
    c = AgentClient([[("loeschen", {"pfad": "/a.txt"})], [("loeschen", {"pfad": "/a.txt"})]])
    run_quality(c, ["m"], [_agent_item(fail_once={"loeschen": "Dienst weg"})], PRESET, out)
    assert read(out)[1]["verdict"] == "correct"


def test_agent_item_max_steps_and_verlauf_truncated(tmp_path):
    big = {"pfad": "/" + "x" * 30000}
    c = AgentClient([[("loeschen", big)]] * 5)
    run_quality(c, ["m"], [_agent_item(max_steps=2)], PRESET, tmp_path)
    r = read(tmp_path)[1]
    assert r["stopped_reason"] == "max_steps" and r["steps"] == 2
    assert len(r["verlauf"]) == 20000 and r["verdict"] == "wrong"


def test_agent_item_error(tmp_path):
    class Boom(AgentClient):
        def chat(self, model, messages, **kw):
            if messages[-1]["content"].startswith("Lösche"):
                raise OllamaError("kaputt")
            return super().chat(model, messages, **kw)

    run_quality(Boom([]), ["m"], [_agent_item()], PRESET, tmp_path)
    assert read(tmp_path)[1]["verdict"] == "error"


def test_tools_without_agent_single_turn(tmp_path):
    it = dataclasses.replace(mk(1), tools=[{"type": "function"}])
    c = AgentClient([])
    run_quality(c, ["m"], [it], PRESET, tmp_path)
    r = read(tmp_path)[1]
    assert "steps" not in r and len(c.calls) == 1


TC_TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]


def _tc_item():
    return Item(
        id="tool_calling/t/1",
        area="tool_calling",
        subtype="t",
        prompt="Wetter in Köln?",
        scorer="tool_ast",
        spec={"expected": [{"name": "get_weather", "args": {"city": "Köln"}}]},
        reference="",
        reference_tool_calls=[{"function": {"name": "get_weather", "arguments": {"city": "Köln"}}}],
        tools=TC_TOOLS,
    )


def test_text_tool_call_is_format_error(tmp_path):
    reply = '```json\n{"name": "get_weather", "arguments": {"city": "Köln"}}\n```'
    c = FakeClient(reply=lambda text: reply)
    run_quality(c, ["m"], [_tc_item()], PRESET, tmp_path)
    r = read(tmp_path)[1]
    assert r["verdict"] == "format_error" and r["points"] == 0.0
    assert "als Text" in r["detail"]


def test_plain_text_without_call_stays_wrong(tmp_path):
    c = FakeClient(reply=lambda text: "In Köln scheint die Sonne.")
    run_quality(c, ["m"], [_tc_item()], PRESET, tmp_path)
    assert read(tmp_path)[1]["verdict"] == "wrong"


def test_agent_text_tool_call_is_format_error(tmp_path):
    class TextAgent(AgentClient):
        def chat(self, model, messages, **kw):
            r = super().chat(model, messages, **kw)
            if messages[-1]["content"].startswith("Lösche"):
                return dataclasses.replace(
                    r, content='{"name": "loeschen", "arguments": {"pfad": "/a.txt"}}'
                )
            return r

    run_quality(TextAgent([]), ["m"], [_agent_item()], PRESET, tmp_path)
    r = read(tmp_path)[1]
    assert r["verdict"] == "format_error" and r["tool_calls_made"] == []


def test_unsupported_tools_own_verdict(tmp_path):
    class NoTools(FakeClient):
        def chat(self, model, messages, *, tools=None, **kw):
            if tools:
                raise OllamaError('POST /api/chat: HTTP 400: {"error":"m does not support tools"}')
            return super().chat(model, messages, tools=tools, **kw)

    run_quality(NoTools(), ["m"], [_tc_item(), mk(2)], PRESET, tmp_path)
    rows = {r["item_id"]: r for r in read(tmp_path) if r.get("phase") == "item"}
    assert rows["tool_calling/t/1"]["verdict"] == "unsupported"
    assert rows["extraction/t/2"]["verdict"] == "correct"
    s = summary.summarize(read(tmp_path))["models"]["m"]
    assert s["total"]["unsupported"] == 1 and s["total"]["accuracy"] == 1.0
    assert summary.render_table({"models": {"m": s}}).row_count == 3
