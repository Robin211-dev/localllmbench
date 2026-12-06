import json
import re
from pathlib import Path

import pytest

from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import ANSWER_LINE_HINT, Item, check_reference

ROOT = Path(__file__).resolve().parents[2]
GERMAN = ROOT / "tasks" / "german" / "items.jsonl"
CLS_LEGACY = ROOT / "tasks" / "classification" / "legacy.jsonl"
INS_LEGACY = ROOT / "tasks" / "instruction" / "legacy.jsonl"
SUBTYPES = {
    "kasus",
    "genus",
    "konjugation",
    "rechtschreibung",
    "kommasetzung",
    "das_dass",
    "plural",
}


def _load(path: Path) -> list[Item]:
    return [
        Item.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _verdict(item: Item, content: str) -> Verdict:
    return item.score(ModelOutput(content=content)).verdict


@pytest.fixture(scope="module")
def german() -> list[Item]:
    return _load(GERMAN)


def test_german_count_and_ids(german: list[Item]) -> None:
    assert len(german) >= 80
    assert len({it.id for it in german}) == len(german)
    assert len({it.content_hash() for it in german}) == len(german)
    assert {it.subtype for it in german} == SUBTYPES
    for it in german:
        assert re.fullmatch(rf"german/{it.subtype}/\d+", it.id)
        assert it.area == "german"
        assert it.source == "handwritten"
        assert it.scorer == "exact"
        assert ANSWER_LINE_HINT in it.prompt
        assert it.meta.get("rule")
        assert it.reference == f"Antwort: {it.spec['targets'][0]}"
        check_reference(it)


def test_german_all_alternatives_accepted(german: list[Item]) -> None:
    for it in german:
        for t in it.spec["targets"]:
            assert _verdict(it, f"Antwort: {t}") is Verdict.CORRECT
            assert _verdict(it, f"Überlegung...\nAntwort: {t}.") is Verdict.CORRECT


def test_german_format_error_and_garbage(german: list[Item]) -> None:
    for it in german:
        assert _verdict(it, it.spec["targets"][0]) is Verdict.FORMAT_ERROR
        assert _verdict(it, "Antwort: qwertz") is Verdict.WRONG


WRONG_PAIRS = {
    "german/kasus/1": "der Mann",
    "german/kasus/2": "den Opfer",
    "german/kasus/3": "den Lehrer",
    "german/kasus/4": "die Eltern",
    "german/kasus/5": "dem Park",
    "german/kasus/6": "meinem Nachbar",
    "german/kasus/7": "das Fahrrad",
    "german/kasus/8": "dem Hund",
    "german/kasus/9": "die Schülerin",
    "german/kasus/10": "der Verkäuferin",
    "german/kasus/11": "dem Tisch",
    "german/kasus/12": "den Tisch",
    "german/genus/1": "die",
    "german/genus/2": "der",
    "german/genus/3": "die",
    "german/genus/4": "die",
    "german/genus/5": "der",
    "german/genus/8": "das",
    "german/das_dass/1": "das",
    "german/das_dass/2": "dass",
    "german/das_dass/3": "das",
    "german/das_dass/4": "Dass",
    "german/das_dass/7": "dass",
    "german/das_dass/9": "Dass",
    "german/das_dass/11": "das",
    "german/konjugation/1": "gehte",
    "german/konjugation/2": "fahrst",
    "german/konjugation/3": "lesst",
    "german/konjugation/4": "seit",
    "german/konjugation/9": "gelest",
    "german/plural/1": "die Buchs",
    "german/plural/2": "die Apfeln",
    "german/plural/3": "die Auto",
    "german/plural/8": "die Mädchens",
    "german/plural/9": "die Stadts",
}


@pytest.mark.parametrize(("item_id", "wrong"), sorted(WRONG_PAIRS.items()))
def test_wrong_alternative_is_wrong(german: list[Item], item_id: str, wrong: str) -> None:
    it = next(x for x in german if x.id == item_id)
    assert wrong not in it.spec["targets"]
    assert _verdict(it, f"Antwort: {wrong}") is Verdict.WRONG


def test_uncorrected_sentence_is_wrong(german: list[Item]) -> None:
    """Rechtschreibung/Kommasetzung: der unveränderte Satz aus dem Prompt ist falsch."""
    checked = 0
    for it in german:
        if it.subtype not in {"rechtschreibung", "kommasetzung"}:
            continue
        m = re.search(r"^Satz: (.+)$", it.prompt, re.MULTILINE)
        assert m
        original = m.group(1)
        assert original not in it.spec["targets"]
        assert _verdict(it, f"Antwort: {original}") is Verdict.WRONG
        checked += 1
    assert checked >= 20


def test_legacy_files_load() -> None:
    cls = _load(CLS_LEGACY)
    ins = _load(INS_LEGACY)
    assert len(cls) >= 1
    assert len(ins) == 3
    ids = [it.id for it in cls + ins]
    assert len(set(ids)) == len(ids)
    for it in cls + ins:
        assert it.source == "legacy"
        assert it.meta["legacy_id"]
        check_reference(it)
    assert all(it.scorer == "label" and it.area == "classification" for it in cls)
    assert all(it.scorer == "ifeval_rules" and it.area == "instruction" for it in ins)


def test_legacy_classification_perturbation() -> None:
    for it in _load(CLS_LEGACY):
        assert ANSWER_LINE_HINT in it.prompt
        other = next(x for x in it.spec["labels"] if x != it.spec["target"])
        assert _verdict(it, f"Antwort: {other}") is Verdict.WRONG
        assert _verdict(it, it.spec["target"]) is Verdict.FORMAT_ERROR


def test_legacy_instruction_perturbation() -> None:
    ins = {it.meta["legacy_id"]: it for it in _load(INS_LEGACY)}
    one = ins["instruction_following_1"]
    assert _verdict(one, one.reference + "\n- noch ein Punkt.") is Verdict.WRONG
    assert _verdict(one, one.reference.rstrip(".")) is Verdict.WRONG
    two = ins["instruction_following_2"]
    assert _verdict(two, "Hey Tom, bis Freitag bitte.") is Verdict.WRONG
    three = ins["instruction_following_3"]
    assert _verdict(three, three.reference.replace("12. März 2026", "[DATUM]")) is Verdict.WRONG
    assert _verdict(three, "Agenda\n" + three.reference) is Verdict.WRONG
