from collections import Counter

import pytest

from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import ANSWER_LINE_HINT, Item, check_reference
from llmbench.tasks.gen import classification

SEEDS = [1, 2, 3, 4, 5]
EXPECTED = {
    "support_ticket": {"Rechnung", "Technik", "Versand", "Kündigung", "Sonstiges"},
    "beschwerde_dringlichkeit": {"niedrig", "mittel", "hoch"},
    "intent": {"Termin_buchen", "Termin_absagen", "Auskunft", "Beschwerde"},
    "stimmung": {"positiv", "neutral", "negativ"},
}


def _verdict(item: Item, content: str) -> Verdict:
    return item.score(ModelOutput(content=content)).verdict


def test_area() -> None:
    assert classification.AREA == "classification"


def test_determinism() -> None:
    assert classification.generate(1, 20) == classification.generate(1, 20)
    assert classification.generate(1, 20) != classification.generate(2, 20)


@pytest.mark.parametrize("seed", SEEDS)
def test_items_valid(seed: int) -> None:
    items = classification.generate(seed, 60)
    assert len(items) == 60
    assert len({it.id for it in items}) == 60
    assert len({it.content_hash() for it in items}) == 60
    for it in items:
        check_reference(it)
        assert it.area == "classification"
        assert it.scorer == "label"
        assert it.source == "generator"
        assert ANSWER_LINE_HINT in it.prompt
        for label in it.spec["labels"]:
            assert label in it.prompt.split("Erlaubte Labels:")[1].split("\n")[0]
        assert it.reference == f"Antwort: {it.spec['target']}"


@pytest.mark.parametrize("seed", SEEDS)
def test_perturbation_and_format_error(seed: int) -> None:
    for it in classification.generate(seed, 60):
        others = [x for x in it.spec["labels"] if x != it.spec["target"]]
        for other in others:
            assert _verdict(it, f"Antwort: {other}") is Verdict.WRONG
        assert _verdict(it, it.spec["target"]) is Verdict.FORMAT_ERROR
        assert _verdict(it, "Ich denke, das passt.") is Verdict.FORMAT_ERROR
        assert _verdict(it, "Antwort: Unsinn") is Verdict.FORMAT_ERROR


@pytest.mark.parametrize("seed", SEEDS)
def test_label_balance(seed: int) -> None:
    items = classification.generate(seed, 60)
    assert {it.subtype for it in items} == set(EXPECTED)
    for sub, labels in EXPECTED.items():
        counts = Counter(it.spec["target"] for it in items if it.subtype == sub)
        assert set(counts) == labels
        assert max(counts.values()) / sum(counts.values()) <= 0.5
    overall = Counter(it.spec["target"] for it in items)
    assert max(overall.values()) / 60 <= 0.5


def test_building_blocks_size() -> None:
    for pool in (
        classification.SUPPORT_CORE,
        classification.DRING_SIGNALS,
        classification.INTENT_CORE,
        classification.STIMMUNG_CORE,
    ):
        assert all(len(v) >= 8 for v in pool.values())


def test_small_n() -> None:
    assert classification.generate(7, 0) == []
    assert len(classification.generate(7, 3)) == 3
