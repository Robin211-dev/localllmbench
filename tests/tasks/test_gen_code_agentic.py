"""Generator code_agentic: Determinismus, Struktur, Referenz (echte Sandbox)."""

from __future__ import annotations

import json

import pytest

from llmbench.agentic.codelab import count_tests
from llmbench.agentic.reference import check_agentic_reference, run_calls
from llmbench.sandbox import sandbox_available
from llmbench.scorers.base import Verdict
from llmbench.tasks.gen import code_agentic
from llmbench.tasks.registry import load_area

_OK, _DETAIL = sandbox_available()
needs_sandbox = pytest.mark.skipif(not _OK, reason=f"Sandbox nicht verfügbar: {_DETAIL}")


def test_deterministic_and_structure():
    a = code_agentic.generate(1, 10)
    assert [i.to_dict() for i in a] == [i.to_dict() for i in code_agentic.generate(1, 10)]
    assert len(a) == 10 and len({i.id for i in a}) == 10
    assert {i.meta["source_id"] for i in a} != {
        i.meta["source_id"] for i in code_agentic.generate(2, 10)
    }
    for it in a:
        assert it.area == "code_agentic" and it.scorer == "unit_tests"
        assert count_tests(it.spec["tests"]) >= 4
        assert it.meta["agent"]["env"] == "codelab" and it.meta["agent"]["max_steps"] == 6
        assert "tests_ausfuehren" in it.prompt and "abgeben" in it.prompt
        assert [c["function"]["name"] for c in it.reference_tool_calls] == [
            "tests_ausfuehren",
            "abgeben",
        ]
        assert [t["function"]["name"] for t in it.tools] == ["tests_ausfuehren", "abgeben"]
        json.dumps(it.to_dict())


def test_registry_loads():
    items = load_area("code_agentic", 1, 10)
    assert len(items) == 10


@needs_sandbox
def test_reference_correct_and_broken_wrong():
    for it in code_agentic.generate(1, 10):
        check_agentic_reference(it)
        assert run_calls(it, it.reference_tool_calls).verdict is Verdict.CORRECT
        assert run_calls(it, it.reference_tool_calls[:-1]).verdict is Verdict.WRONG
