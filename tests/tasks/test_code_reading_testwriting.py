"""Code-Aufgaben: code_lesen (exact) und tests_schreiben (mutation_tests).

Ziele und Mutanten sind maschinell belegt: Programme laufen in der Sandbox, Mutanten
werden über Zeugen-Aufrufe vom Original unterschieden.
"""

import json
from pathlib import Path

import pytest

from llmbench.sandbox import python_cmd, run_in_sandbox, sandbox_available
from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import ANSWER_LINE_HINT, Item, check_reference

ROOT = Path(__file__).resolve().parents[2]
READING = ROOT / "tasks" / "code" / "reading.jsonl"
TESTWRITING = ROOT / "tasks" / "code" / "testwriting.jsonl"

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="Sandbox nicht verfügbar")


def _load(path: Path) -> list[Item]:
    return [
        Item.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


READING_ITEMS = _load(READING)
TW_ITEMS = _load(TESTWRITING)


def _verdict(item: Item, content: str) -> Verdict:
    return item.score(ModelOutput(content=content)).verdict


def test_reading_structure() -> None:
    assert len(READING_ITEMS) == 25
    assert [i.id for i in READING_ITEMS] == [f"code/code_lesen/{n}" for n in range(1, 26)]
    for it in READING_ITEMS:
        assert (it.area, it.subtype, it.scorer, it.source) == (
            "code",
            "code_lesen",
            "exact",
            "handwritten",
        )
        assert ANSWER_LINE_HINT in it.prompt
        assert "Was gibt dieses Programm aus?" in it.prompt
        prog = it.meta["program"]
        assert 5 <= len(prog.splitlines()) <= 25
        assert f"```python\n{prog}\n```" in it.prompt
        assert it.meta["distractor"] != it.spec["targets"][0]
    assert len({i.prompt for i in READING_ITEMS}) == 25


@pytest.mark.parametrize("item", READING_ITEMS, ids=lambda i: i.id)
def test_reading_program_output_matches_target(item: Item) -> None:
    res = run_in_sandbox(
        {"main.py": item.meta["program"] + "\n"}, [*python_cmd(), "main.py"], timeout_s=5
    )
    assert res.returncode == 0, res.stderr
    out = res.stdout.strip()
    assert "\n" not in out
    assert out == item.spec["targets"][0]
    assert not res.stderr.strip()


@pytest.mark.parametrize("item", READING_ITEMS, ids=lambda i: i.id)
def test_reading_reference_and_distractor(item: Item) -> None:
    check_reference(item)
    assert _verdict(item, f"Antwort: {item.meta['distractor']}") is Verdict.WRONG
    assert _verdict(item, item.spec["targets"][0]) is not Verdict.CORRECT  # ohne Marker


def test_testwriting_structure() -> None:
    assert len(TW_ITEMS) == 15
    assert [i.id for i in TW_ITEMS] == [f"code/tests_schreiben/{n}" for n in range(1, 16)]
    for it in TW_ITEMS:
        assert (it.area, it.subtype, it.scorer, it.source) == (
            "code",
            "tests_schreiben",
            "mutation_tests",
            "handwritten",
        )
        muts = it.spec["mutants"]
        assert 3 <= len(muts) <= 5
        assert len(set(muts)) == len(muts)
        assert it.spec["original"] not in muts
        assert len(it.meta["mutant_witness"]) == len(muts)
        assert it.spec["min_killed"] in (0.8, 1.0)
        if it.spec["min_killed"] < 1.0:
            assert it.meta.get("min_killed_reason")
        assert it.spec["original"] in it.prompt
        assert f"from solution import {it.meta['function']}" in it.prompt


@pytest.mark.parametrize("item", TW_ITEMS, ids=lambda i: i.id)
def test_testwriting_reference_kills_all(item: Item) -> None:
    s = check_reference(item)
    assert s.extracted == {
        "original": "ok",
        "killed": len(item.spec["mutants"]),
        "total": len(item.spec["mutants"]),
    }


@pytest.mark.parametrize("item", TW_ITEMS, ids=lambda i: i.id)
def test_testwriting_bad_tests(item: Item) -> None:
    weak = "```python\ndef test_x():\n    assert True\n```"
    assert _verdict(item, weak) is not Verdict.CORRECT
    failing = item.reference + "\n\n```python\ndef test_x():\n    assert False\n```"
    assert _verdict(item, failing) is Verdict.WRONG
    only_fail = item.reference.replace(
        "```python\n", "```python\ndef test_zz():\n    assert False\n\n", 1
    )
    assert _verdict(item, only_fail) is Verdict.WRONG
    assert _verdict(item, "Ich weiß es nicht.") is not Verdict.CORRECT


def _witness(src: str, expr: str) -> str:
    main = (
        "import sys\n"
        "sys.path.insert(0, '/work')\n"
        "from solution import *\n"
        "try:\n"
        f"    print(repr({expr}))\n"
        "except Exception as e:\n"
        "    print('EXC', type(e).__name__)\n"
    )
    res = run_in_sandbox(
        {"solution.py": src, "main.py": main}, [*python_cmd(), "main.py"], timeout_s=5
    )
    assert res.returncode == 0, res.stderr
    return res.stdout.strip()


@pytest.mark.parametrize("item", TW_ITEMS, ids=lambda i: i.id)
def test_testwriting_mutants_not_equivalent(item: Item) -> None:
    for mutant, expr in zip(item.spec["mutants"], item.meta["mutant_witness"], strict=True):
        assert _witness(item.spec["original"], expr) != _witness(mutant, expr), (item.id, expr)
