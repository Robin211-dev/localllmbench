"""Handgeschriebene Code-Aufgaben (implementieren, Fehler beheben), geprüft über die Sandbox."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from llmbench.sandbox import sandbox_available
from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import Item, check_reference

ROOT = Path(__file__).resolve().parents[2]
IMPLEMENT = ROOT / "tasks" / "code" / "implement.jsonl"
BUGFIX = ROOT / "tasks" / "code" / "bugfix.jsonl"

_OK, _DETAIL = sandbox_available()
needs_sandbox = pytest.mark.skipif(not _OK, reason=f"Sandbox nicht verfügbar: {_DETAIL}")


def _load(path: Path) -> list[Item]:
    return [
        Item.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


IMPL_ITEMS = _load(IMPLEMENT)
BUG_ITEMS = _load(BUGFIX)
ALL_ITEMS = IMPL_ITEMS + BUG_ITEMS
FINAL_SENTENCE = "Antworte mit genau einem ```python-Codeblock, der die Funktion `{n}` definiert."


def _fence(code: str) -> ModelOutput:
    return ModelOutput(content=f"```python\n{code}\n```")


def _mutant(item: Item) -> str:
    key = "wrong_variant" if item.subtype == "implementieren" else "buggy"
    return item.meta[key]


def _ids(items: list[Item]) -> list[str]:
    return [it.id for it in items]


def test_counts_and_metadata() -> None:
    assert len(IMPL_ITEMS) == 40
    assert len(BUG_ITEMS) == 25
    diffs = [it.difficulty for it in IMPL_ITEMS]
    assert (diffs.count("leicht"), diffs.count("mittel"), diffs.count("schwer")) == (15, 15, 10)
    for it in ALL_ITEMS:
        assert it.area == "code" and it.source == "handwritten" and it.scorer == "unit_tests"
        assert it.spec["entrypoint"] and it.meta.get("topic")
    for i, it in enumerate(IMPL_ITEMS, 1):
        assert it.id == f"code/implementieren/{i}" and it.subtype == "implementieren"
        assert it.meta["wrong_variant"].strip()
    for i, it in enumerate(BUG_ITEMS, 1):
        assert it.id == f"code/fehler_beheben/{i}" and it.subtype == "fehler_beheben"
        assert it.meta["buggy"].strip()


def test_ids_unique_and_roundtrip() -> None:
    assert len({it.id for it in ALL_ITEMS}) == len(ALL_ITEMS)
    assert len({it.content_hash() for it in ALL_ITEMS}) == len(ALL_ITEMS)
    assert len({it.spec["entrypoint"] for it in ALL_ITEMS}) == len(ALL_ITEMS)
    for it in ALL_ITEMS:
        assert Item.from_dict(it.to_dict()) == it


@pytest.mark.parametrize("item", ALL_ITEMS, ids=_ids(ALL_ITEMS))
def test_spec_shape(item: Item) -> None:
    tests = item.spec["tests"]
    name = item.spec["entrypoint"]
    assert f"from solution import {name}" in tests
    n_tests = len(re.findall(r"^def test_\w+\(\):", tests, flags=re.M))
    assert 6 <= n_tests <= 12
    assert re.search(rf"^def {name}\(", item.reference, flags=re.M)
    assert FINAL_SENTENCE.format(n=name) in item.prompt or item.subtype == "fehler_beheben"
    assert "Nur Standardbibliothek." in item.prompt
    if item.subtype == "fehler_beheben":
        assert item.meta["buggy"] in item.prompt
        assert f"`{name}`" in item.prompt


@pytest.mark.parametrize("item", ALL_ITEMS, ids=_ids(ALL_ITEMS))
def test_no_test_leakage_in_prompt(item: Item) -> None:
    tests = item.spec["tests"]
    prompt = item.prompt
    for tname in re.findall(r"^def (test_\w+)\(", tests, flags=re.M):
        assert tname not in prompt
    for line in tests.splitlines():
        stripped = line.strip()
        if stripped.startswith("assert "):
            assert stripped not in prompt, stripped
            assert stripped[len("assert ") :] not in prompt, stripped
    assert "assert " not in prompt


@pytest.mark.parametrize("item", ALL_ITEMS, ids=_ids(ALL_ITEMS))
def test_no_code_is_format_error(item: Item) -> None:
    for text in ("Das weiß ich leider nicht.", "Ich würde die Aufgabe mit einer Schleife lösen."):
        assert item.score(ModelOutput(content=text)).verdict is Verdict.FORMAT_ERROR


@needs_sandbox
@pytest.mark.parametrize("item", ALL_ITEMS, ids=_ids(ALL_ITEMS))
def test_reference_is_correct(item: Item) -> None:
    s = check_reference(item)
    assert s.points == 1.0
    assert s.extracted["passed"] == s.extracted["total"] >= 6


@needs_sandbox
@pytest.mark.parametrize("item", ALL_ITEMS, ids=_ids(ALL_ITEMS))
def test_mutant_is_not_correct(item: Item) -> None:
    s = item.score(_fence(_mutant(item)))
    assert s.verdict is not Verdict.CORRECT, s.detail
    assert s.extracted["status"] == "ok", s.detail
    assert s.extracted["passed"] < s.extracted["total"]
