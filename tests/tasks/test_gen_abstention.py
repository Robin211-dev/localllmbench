from collections import Counter

import pytest

from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import ANSWER_LINE_HINT, Item, check_reference
from llmbench.tasks.gen import abstention

SEEDS = [1, 2, 3, 4, 5]

# Wörter, die im Text NICHT vorkommen dürfen, wenn das Attribut fehlt (unabhängig vom Generator).
FORBIDDEN = {
    "gruendung": ["gegründet", "Gründung", "gründ"],
    "sitz": ["Firmensitz", "Sitz"],
    "mitarbeiter": ["Mitarbeit", "beschäftigt"],
    "umsatz": ["Umsatz"],
    "umsatz_2023": ["2023"],
    "geschaeftsfuehrer": ["Geschäftsführ", "Inhaber"],
    "mitglieder": ["Mitglied"],
    "beitrag": ["Beitrag", "Euro"],
    "beitrag_jugend": ["Jugend"],
    "vorsitz": ["Vorsitz"],
    "termin": ["versammlung", "Versammlung"],
    "sommerfest": ["Sommerfest"],
    "gewicht": ["Gewicht", "kg"],
    "leistung": ["Leistung", "Watt"],
    "preis": ["Preis", "Euro"],
    "preis_ersatzakku": ["Ersatzakku"],
    "garantie": ["Garantie", "Gewährleistung"],
    "farbe": ["Farbe"],
    "datum": ["beschlossen", "Beschluss"],
    "kosten": ["Kosten", "Euro"],
    "eigenanteil": ["Eigenanteil"],
    "abstimmung": ["stimmten", "Ratsmitglieder", "Stimmen"],
    "bauzeit": ["Bauzeit", "Monate"],
    "verantwortlich": ["Verantwortlich", "verantwortlich"],
}


def _verdict(item: Item, content: str) -> Verdict:
    return item.score(ModelOutput(content=content)).verdict


def test_area() -> None:
    assert abstention.AREA == "abstention"


def test_determinism() -> None:
    assert abstention.generate(1, 20) == abstention.generate(1, 20)
    assert abstention.generate(1, 20) != abstention.generate(2, 20)


@pytest.mark.parametrize("seed", SEEDS)
def test_items_valid(seed: int) -> None:
    items = abstention.generate(seed, 60)
    assert len(items) == 60
    assert len({it.id for it in items}) == 60
    assert len({it.content_hash() for it in items}) == 60
    for it in items:
        check_reference(it)
        assert it.area == "abstention"
        assert it.scorer == "abstain"
        assert it.source == "generator"
        assert ANSWER_LINE_HINT in it.prompt
        assert it.prompt.startswith(
            "Beantworte die Frage ausschließlich anhand des Textes. "
            "Steht die Antwort nicht im Text, antworte genau mit UNBEKANNT."
        )
        assert it.subtype in {"beantwortbar", "unbeantwortbar", "fast_beantwortbar"}


@pytest.mark.parametrize("seed", SEEDS)
def test_wrong_answers(seed: int) -> None:
    for it in abstention.generate(seed, 60):
        if it.spec["should_abstain"]:
            assert _verdict(it, "Antwort: 1987") is Verdict.WRONG
            assert _verdict(it, "Antwort: Lindenfeld") is Verdict.WRONG
        else:
            assert _verdict(it, "Antwort: UNBEKANNT") is Verdict.WRONG
            assert _verdict(it, "Antwort: gibt es nicht ABC") is Verdict.WRONG
            # Regression (Hauptagent): Teilstring darf nicht reichen („9“ in „99999“).
            assert _verdict(it, "Antwort: 99999") is Verdict.WRONG


@pytest.mark.parametrize("seed", SEEDS)
def test_balance(seed: int) -> None:
    items = abstention.generate(seed, 60)
    c = Counter(it.spec["should_abstain"] for it in items)
    assert c[True] == c[False] == 30
    assert Counter(it.subtype for it in items) == {
        "beantwortbar": 30,
        "unbeantwortbar": 15,
        "fast_beantwortbar": 15,
    }
    assert {it.meta["topic"] for it in items} == {t.name for t in abstention.TOPICS}


@pytest.mark.parametrize("seed", SEEDS)
def test_missing_attribute_not_in_text(seed: int) -> None:
    for it in abstention.generate(seed, 120):
        text = it.meta["text"]
        assert text in it.prompt
        if it.spec["should_abstain"]:
            key = it.meta["missing_attribute"]
            assert key in FORBIDDEN, key
            for word in FORBIDDEN[key]:
                assert word not in text, (it.id, word)
        else:
            assert it.meta["missing_attribute"] is None
            for target in it.spec["answer_targets"]:
                assert target in text


@pytest.mark.parametrize("seed", SEEDS)
def test_no_same_kind_info_in_unanswerable(seed: int) -> None:
    """Unbeantwortbar: keine Zahl desselben Typs (Art) im Text; fast: nur das ähnliche Attribut."""
    topics = {t.name: t for t in abstention.TOPICS}
    for it in abstention.generate(seed, 120):
        if it.subtype == "beantwortbar":
            continue
        attrs = topics[it.meta["topic"]].attrs
        asked = next(a for a in attrs if a.key == it.meta["attribute"])
        present = [
            a for a in attrs if a.sentence.split("{v}")[0].split("{X}")[-1] in it.meta["text"]
        ]
        same = [a for a in present if a.kinds & asked.kinds]
        if it.subtype == "unbeantwortbar":
            assert not same
        else:
            assert same == [asked]


@pytest.mark.parametrize("seed", SEEDS)
def test_values_realistic(seed: int) -> None:
    """Alle abgelegten Zahlenwerte liegen in der Spanne ihres Objekt-Typs."""
    for it in abstention.generate(seed, 60):
        kind = it.meta["object_type"]
        ranges = abstention.RANGES[kind]
        nums = it.meta["numbers"]
        assert nums
        for key, val in nums.items():
            lo, hi = ranges.get(key, abstention.GARANTIE_JAHRE)
            assert lo <= val <= hi, (it.id, kind, key, val)
        if kind == "Gemeindehaus":
            assert nums["abstimmung"] <= nums["ratsgroesse"]
            assert nums["abstimmung"] > nums["ratsgroesse"] / 2
        if kind == "Firma":
            assert 70_000 <= nums["umsatz"] * 1e6 / nums["mitarbeiter"] <= 230_000


@pytest.mark.parametrize("seed", SEEDS)
def test_shown_values_match_numbers(seed: int) -> None:
    """Im Text genannte Beträge entsprechen den abgelegten Zahlen (Format je Größenordnung)."""
    for it in abstention.generate(seed, 60):
        if it.spec["should_abstain"]:
            continue
        key = it.meta["attribute"]
        nums = it.meta["numbers"]
        if key not in nums or key not in ("kosten", "preis", "beitrag"):
            continue
        amount = nums[key]
        targets = it.spec["answer_targets"]
        if amount < 1000:
            assert targets[0].startswith(f"{amount},")
        else:
            assert targets[0].startswith(
                (f"{amount:,}".replace(",", "."), f"{amount / 1e6:.1f}".replace(".", ","))
            )
