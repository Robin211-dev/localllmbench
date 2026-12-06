import json

import pytest

from llmbench.agentic.reference import check_agentic_reference, run_calls
from llmbench.scorers.base import Verdict
from llmbench.tasks.gen import agentic
from llmbench.tasks.registry import load_area


def test_deterministic():
    a = [i.to_dict() for i in agentic.generate(7, 14)]
    b = [i.to_dict() for i in agentic.generate(7, 14)]
    assert a == b
    assert a != [i.to_dict() for i in agentic.generate(8, 14)]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_reference_and_perturbation(seed):
    items = agentic.generate(seed, 40)
    assert len({i.id for i in items}) == 40
    assert len({i.content_hash() for i in items}) == 40
    assert {i.subtype for i in items} == set(agentic.SUBTYPES)
    for it in items:
        assert run_calls(it, it.reference_tool_calls).verdict is Verdict.CORRECT
        assert run_calls(it, it.reference_tool_calls[:-1]).verdict is not Verdict.CORRECT
        check_agentic_reference(it)
        assert 2 <= len(it.reference_tool_calls) <= 8
        assert it.tools and it.meta["agent"]["initial_state"]
        json.dumps(it.to_dict())  # serialisierbar


def test_fail_once_share_and_retry_in_reference():
    items = agentic.generate(1, 80)
    failing = [i for i in items if i.meta["agent"].get("fail_once")]
    assert 0.1 < len(failing) / len(items) < 0.45
    for it in failing:
        (tool,) = it.meta["agent"]["fail_once"]
        names = [c["function"]["name"] for c in it.reference_tool_calls]
        k = names.index(tool)
        assert names[k + 1] == tool  # Wiederholung direkt nach dem Fehlversuch
        # ohne Wiederholung schlägt der erste (injizierte) Fehler durch
        without = it.reference_tool_calls[:k] + it.reference_tool_calls[k + 1 :]
        assert run_calls(it, without).verdict is not Verdict.CORRECT


def test_registry_loads_agentic():
    items = load_area("agentic", 5, 10)
    assert len(items) == 10 and all(i.scorer == "end_state" for i in items)


def test_missing_generator_gives_empty(monkeypatch):
    from llmbench.tasks import registry

    monkeypatch.setattr(registry, "_generator", lambda area: None)
    assert load_area("long_context", 1, 5) == []
