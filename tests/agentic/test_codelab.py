"""CodeLab-Umgebung: sichtbare Tests, Abgabe, Bewertung gegen alle Tests (echte Sandbox)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from llmbench.agentic.codelab import CodeLab, count_tests, score_episode, visible_tests
from llmbench.agentic.envs import make_env
from llmbench.sandbox import sandbox_available
from llmbench.scorers.base import Verdict
from llmbench.tasks.base import Item

_OK, _DETAIL = sandbox_available()
needs_sandbox = pytest.mark.skipif(not _OK, reason=f"Sandbox nicht verfügbar: {_DETAIL}")

TESTS = """from solution import f


def test_fall_01():
    assert f(1) == 2


def test_fall_02():
    assert f(2) == 4


def test_fall_03():
    assert f(10) == 20


def test_fall_04():
    assert f(-1) == -2


def test_fall_05():
    assert f(0) == 0
"""
GOOD = "def f(x):\n    return 2 * x\n"
# besteht nur die sichtbaren Tests (fall_01-03), scheitert an den verborgenen
ONLY_VISIBLE = "def f(x):\n    return 2 * x if x > 0 else 99\n"
INITIAL = {"tests": TESTS, "entrypoint": "f", "timeout_s": 5}
SPEC = {"tests": TESTS, "entrypoint": "f", "timeout_s": 5}


def _item() -> Item:
    return Item(
        id="code/x/1",
        area="code",
        subtype="x",
        prompt="p",
        scorer="unit_tests",
        spec=dict(SPEC),
        reference="",
        meta={"agent": {"env": "codelab", "initial_state": INITIAL, "max_steps": 6}},
    )


def test_split_is_half_rounded_up():
    assert count_tests(TESTS) == 5
    vis = visible_tests(TESTS)
    assert count_tests(vis) == 3
    assert "test_fall_03" in vis and "test_fall_04" not in vis
    assert "from solution import f" in vis


def test_state_and_tools():
    env = make_env("codelab", INITIAL)
    assert env.state == {"abgabe": None, "testlaeufe": 0}
    assert [t["function"]["name"] for t in env.tools()] == ["tests_ausfuehren", "abgeben"]
    assert "Unbekanntes Tool" in env.call("x", {})


def test_double_submit_and_no_submission():
    env = CodeLab(INITIAL)
    it = _item()
    s = score_episode(env, it)
    assert s.verdict is Verdict.WRONG and "keine Abgabe" in s.detail
    assert json.loads(env.call("abgeben", {"code": "a"})) == {"ok": True}
    assert "fehler" in json.loads(env.call("abgeben", {"code": "b"}))
    assert env.state["abgabe"] == "a"
    assert "fehler" in json.loads(env.call("abgeben", {"code": 1}))


@needs_sandbox
def test_visible_tests_run_and_counter():
    env = CodeLab(INITIAL)
    out = json.loads(env.call("tests_ausfuehren", {"code": ONLY_VISIBLE}))
    assert out["gesamt"] == 3 and len(out["bestanden"]) == 3 and out["fehlgeschlagen"] == []
    out = json.loads(env.call("tests_ausfuehren", {"code": "def f(x):\n    return x\n"}))
    assert out["gesamt"] == 3 and out["bestanden"] == []
    assert {r["test"] for r in out["fehlgeschlagen"]} == {
        "test_fall_01",
        "test_fall_02",
        "test_fall_03",
    }
    assert all(len(r["meldung"]) <= 300 for r in out["fehlgeschlagen"])
    assert env.state["testlaeufe"] == 2


@needs_sandbox
def test_long_message_truncated_and_load_error():
    env = CodeLab(INITIAL)
    code = "def f(x):\n    raise ValueError('" + "x" * 1000 + "')\n"
    out = json.loads(env.call("tests_ausfuehren", {"code": code}))
    assert out["fehlgeschlagen"] and all(len(r["meldung"]) <= 300 for r in out["fehlgeschlagen"])
    out = json.loads(env.call("tests_ausfuehren", {"code": "def f(:"}))
    assert "syntax_error" in out["fehler"] and len(out["fehler"]) <= 300


@needs_sandbox
def test_scoring_covers_hidden_tests():
    it = _item()
    ok = CodeLab(INITIAL)
    ok.call("abgeben", {"code": GOOD})
    assert score_episode(ok, it).verdict is Verdict.CORRECT
    part = CodeLab(INITIAL)
    assert json.loads(part.call("tests_ausfuehren", {"code": ONLY_VISIBLE}))["fehlgeschlagen"] == []
    part.call("abgeben", {"code": ONLY_VISIBLE})
    s = score_episode(part, it)
    assert s.verdict is Verdict.WRONG and 0 < s.points < 1


def test_score_episode_default_uses_end_state():
    env = make_env("dateien", {"dateien": {}})
    item = SimpleNamespace(spec={"expected": {"dateien": {}}})
    assert score_episode(env, item).verdict is Verdict.CORRECT


# ------------------------------------------------------- Runner und Rescore


class _Client:
    """Fake-Client: spielt Tool-Aufrufe der Reihe nach, danach Abschlusstext."""

    def __init__(self, script):
        self.script = list(script)

    def unload(self, model):
        pass

    def chat(self, model, messages, *, options, think, tools=None, **kw):
        from llmbench.ollama.client import ChatResult

        calls = self.script.pop(0) if self.script and tools else []
        return ChatResult(
            content="" if calls else "Fertig.",
            thinking="",
            tool_calls=[{"function": {"name": n, "arguments": a}} for n, a in calls],
            done_reason="stop",
            prompt_eval_count=5,
            prompt_eval_duration_ns=10,
            eval_count=3,
            eval_duration_ns=30,
            wall_total_ns=1,
        )


def _run(tmp_path, script):
    from llmbench.config import Preset
    from llmbench.runner.quality import load_results, run_quality

    preset = Preset(num_ctx=2048, num_predict=64, temperature=0, seed=3, think=False)
    run_quality(_Client(script), ["m"], [_item()], preset, tmp_path)
    return [r for r in load_results(tmp_path / "results.jsonl") if r.get("phase") == "item"][0]


@needs_sandbox
def test_runner_integration_correct_and_hidden_fail(tmp_path):
    good = [[("tests_ausfuehren", {"code": GOOD})], [("abgeben", {"code": GOOD})]]
    r = _run(tmp_path / "a", good)
    assert r["verdict"] == "correct" and r["points"] == 1.0
    assert [c["name"] for c in r["tool_calls_made"]] == ["tests_ausfuehren", "abgeben"]
    r = _run(tmp_path / "b", [[("abgeben", {"code": ONLY_VISIBLE})]])
    assert r["verdict"] == "wrong"


def test_runner_no_submission_is_wrong(tmp_path):
    r = _run(tmp_path, [])
    assert r["verdict"] == "wrong" and "keine Abgabe" in r["detail"]


@needs_sandbox
def test_rescore_replay():
    from llmbench.analysis.rescore import rescore_records

    it = _item()
    rec = {
        "model": "m",
        "phase": "item",
        "item_id": it.id,
        "content_hash": it.content_hash(),
        "content": "Fertig.",
        "thinking": "",
        "tool_calls": [],
        "verdict": "wrong",
        "points": 0.0,
        "detail": "alt",
        "extracted": "",
        "tool_calls_made": [{"name": "abgeben", "arguments": {"code": GOOD}}],
    }
    out, _ = rescore_records({it.id: it}, [rec])
    assert out[0]["verdict"] == "correct"
    out, _ = rescore_records({it.id: it}, [{**rec, "verdict": "correct", "tool_calls_made": []}])
    assert out[0]["verdict"] == "wrong" and "keine Abgabe" in out[0]["detail"]
