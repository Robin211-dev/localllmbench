from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from llmbench.analysis.rescore import RescoreStats, rescore_records, rescore_run
from llmbench.runner.quality import TEXT_CALL_DETAIL
from llmbench.tasks.base import Item

RUN = Path(__file__).resolve().parents[2] / "runs" / "20261206-175346-c979"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "wetter",
            "description": "x",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
]
TEXT_CALL = '{"name": "wetter", "arguments": {}}'

T_NEU = {"titel": "Neu", "datum": "2026-08-01", "start": "09:00", "ende": "10:00"}
T_ALT = {"titel": "Alt", "datum": "2026-08-02", "start": "09:00", "ende": "10:00"}
CALL = {"name": "termin_anlegen", "arguments": T_NEU}


def _plain(**kw: Any) -> Item:
    d: dict[str, Any] = dict(
        id="classification/x/1",
        area="tool_calling",
        subtype="x",
        prompt="p",
        scorer="exact",
        spec={"targets": ["ja"]},
        reference="Antwort: ja",
        tools=TOOLS,
    )
    d.update(kw)
    return Item(**d)


def _agent(fail_once: dict[str, str] | None = None, expected: dict | None = None) -> Item:
    ag: dict[str, Any] = {"env": "kalender", "initial_state": {"termine": {"t1": T_ALT}}}
    if fail_once:
        ag["fail_once"] = fail_once
    exp = expected or {"termine": {"t1": T_ALT, "t2": T_NEU}}
    return Item(
        id="agentic/k/1",
        area="agentic",
        subtype="k",
        prompt="p",
        scorer="end_state",
        spec={"expected": exp},
        reference="Erledigt.",
        meta={"agent": ag},
    )


def _rec(item: Item, **kw: Any) -> dict[str, Any]:
    r: dict[str, Any] = {
        "model": "m",
        "phase": "item",
        "item_id": item.id,
        "content_hash": item.content_hash(),
        "content": "",
        "thinking": "",
        "tool_calls": [],
        "verdict": "wrong",
        "points": 0.0,
        "detail": "alt",
        "extracted": "",
    }
    r.update(kw)
    return r


def _one(item: Item, rec: dict[str, Any]) -> tuple[dict[str, Any], RescoreStats]:
    out, st = rescore_records({item.id: item}, [rec])
    return out[0], st


def test_unsupported() -> None:
    it = _plain()
    rec = _rec(
        it, verdict="error", detail="registry.ollama.ai/x does not support tools (status 400)"
    )
    out, st = _one(it, rec)
    assert out["verdict"] == "unsupported"
    assert out["orig_verdict"] == "error" and out["rescored"] is True
    assert st.transitions == {"error→unsupported": 1} and st.changed == 1


def test_other_error_and_task_error_stay() -> None:
    it = _plain()
    for v in ("error", "task_error"):
        out, st = _one(it, _rec(it, verdict=v, detail="Timeout"))
        assert out["verdict"] == v and st.changed == 0


def test_text_call_single() -> None:
    it = _plain()
    out, st = _one(it, _rec(it, content=TEXT_CALL))
    assert out["verdict"] == "format_error" and out["points"] == 0.0
    assert st.transitions == {"wrong→format_error": 1}


def test_plain_correct_unchanged_and_native_call_not_format_error() -> None:
    it = _plain()
    out, st = _one(it, _rec(it, content="Antwort: ja", verdict="correct", points=1.0))
    assert out["verdict"] == "correct" and st.changed == 0
    out, _ = _one(it, _rec(it, content=TEXT_CALL, tool_calls=[{"function": {"name": "wetter"}}]))
    assert out["detail"] != TEXT_CALL_DETAIL


def test_task_error() -> None:
    it = _plain(scorer="end_state", spec={}, tools=None)
    out, st = _one(it, _rec(it, verdict="correct"))
    assert out["verdict"] == "task_error"
    assert st.transitions == {"correct→task_error": 1}


def test_agent_replay_correct_and_wrong() -> None:
    it = _agent()
    out, _ = _one(it, _rec(it, tool_calls_made=[CALL], verdict="wrong"))
    assert out["verdict"] == "correct" and out["points"] == 1.0
    out, st = _one(it, _rec(it, tool_calls_made=[], verdict="correct", content="Erledigt."))
    assert out["verdict"] == "wrong" and st.transitions == {"correct→wrong": 1}


def test_agent_text_call_rule() -> None:
    it = _agent()
    content = json.dumps({"name": "termin_anlegen", "arguments": T_NEU})
    out, _ = _one(it, _rec(it, tool_calls_made=[], content=content, verdict="wrong"))
    assert out["verdict"] == "format_error"
    # mit nativen Aufrufen greift die Regel nicht
    out, _ = _one(
        it,
        _rec(
            it,
            tool_calls_made=[{"name": "termin_loeschen", "arguments": {"id": "t1"}}],
            content=content,
        ),
    )
    assert out["verdict"] == "wrong"


def test_agent_fail_once_replay() -> None:
    it = _agent(fail_once={"termin_anlegen": "Dienst belegt"})
    out, _ = _one(it, _rec(it, tool_calls_made=[CALL, CALL]))
    assert out["verdict"] == "correct"
    # nur ein Aufruf: der schlägt wegen fail_once fehl
    out, _ = _one(it, _rec(it, tool_calls_made=[CALL], verdict="correct"))
    assert out["verdict"] == "wrong"


def test_missing_item_and_hash_mismatch() -> None:
    it = _plain()
    rec = _rec(it, content=TEXT_CALL)
    out, st = rescore_records({}, [rec])
    assert out == [rec] and st.skipped == 1 and st.changed == 0
    bad = _rec(it, content=TEXT_CALL, content_hash="deadbeef")
    out, st = rescore_records({it.id: it}, [bad])
    assert out == [bad] and "rescored" not in out[0] and st.skipped == 1


def test_non_item_phase_passthrough_and_input_unchanged() -> None:
    it, ag = _plain(), _agent()
    recs = [
        {"model": "m", "phase": "warmup", "x": 1},
        _rec(it, content=TEXT_CALL),
        _rec(ag, tool_calls_made=[CALL]),
    ]
    before = copy.deepcopy(recs)
    out, st = rescore_records({it.id: it, ag.id: ag}, recs)
    assert recs == before
    assert out[0] == recs[0] and out[0] is not recs[0]
    assert st.total == 2 and len(out) == 3
    out[1]["tool_calls"].append(1)
    assert recs == before


@pytest.mark.skipif(not RUN.is_dir(), reason="Lauf nicht vorhanden")
def test_real_run() -> None:
    raw = [json.loads(x) for x in (RUN / "results.jsonl").read_text().splitlines() if x.strip()]
    out, st = rescore_run(RUN)
    assert len(out) == len(raw)
    tc = [r for r in out if r.get("phase") == "item" and r["area"] in ("tool_calling", "agentic")]
    gemma = [r for r in tc if r["model"].startswith("gemma3")]
    assert gemma and all(r["verdict"] == "unsupported" for r in gemma)
    coder = [
        r for r in tc if r["model"].startswith("qwen2.5-coder") and r["verdict"] == "format_error"
    ]
    assert coder
    assert st.transitions.get("wrong→correct", 0) == 0
    for r in out:
        if r.get("phase") == "item" and r["area"] == "agentic":
            assert not (r["orig_verdict"] == "wrong" and r["verdict"] == "correct")
    print(st.transitions)
