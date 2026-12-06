import re

from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.scorers.ifeval_rules import count_words
from llmbench.scorers.normalize import norm_text
from llmbench.tasks.base import Item, check_reference
from llmbench.tasks.gen import summary

SEEDS = [1, 2, 3]


def _items() -> list[Item]:
    return [it for s in SEEDS for it in summary.generate(s, 30)]


ITEMS = _items()


def _verdict(item: Item, content: str) -> Verdict:
    return item.score(ModelOutput(content=content)).verdict


def _n(s: str) -> str:
    return norm_text(s, fold_umlauts=True)


def test_determinismus() -> None:
    assert [i.to_dict() for i in summary.generate(5, 8)] == [
        i.to_dict() for i in summary.generate(5, 8)
    ]


def test_struktur() -> None:
    assert {i.subtype for i in ITEMS} == set(summary.KINDS)
    assert len({i.id for i in ITEMS}) == len(ITEMS)
    for it in ITEMS:
        sp = it.spec
        assert it.scorer == "key_facts" and it.area == "summary"
        assert 4 <= len(sp["facts"]) <= 6
        assert 2 <= len(sp["traps"]) <= 3
        assert sp["min_recall"] == 0.75
        assert 250 <= count_words(it.meta["text"]) <= 450
        assert f"höchstens {sp['max_words']} Wörtern" in it.prompt
        assert "konkreten Zahlen und Namen" in it.prompt
        assert it.meta["text"] in it.prompt


def test_referenz_korrekt() -> None:
    for it in ITEMS:
        check_reference(it)
        assert count_words(it.reference) <= it.spec["max_words"]


def test_referenz_plus_falle_falsch() -> None:
    for it in ITEMS:
        for t in it.spec["traps"]:
            assert _verdict(it, f"{it.reference} Außerdem: {t}.") is Verdict.WRONG, it.id


def test_halbe_fakten_falsch() -> None:
    for it in ITEMS:
        parts = it.meta["summary_parts"]
        half = " ".join(parts[: len(parts) // 2])
        assert _verdict(it, half) is Verdict.WRONG, it.id


def test_ein_fehlender_fakt_noch_ok_bei_vielen() -> None:
    it = next(i for i in ITEMS if len(i.spec["facts"]) >= 4)
    parts = it.meta["summary_parts"]
    assert _verdict(it, " ".join(parts[1:])) is Verdict.CORRECT


def test_zu_lang_falsch() -> None:
    for it in ITEMS:
        filler = " ".join(["Außerdem"] * (it.spec["max_words"] + 5))
        assert _verdict(it, f"{it.reference} {filler}") is Verdict.WRONG


def test_fallen_nicht_im_text() -> None:
    for it in ITEMS:
        text = _n(it.meta["text"])
        for t in it.spec["traps"]:
            assert _n(t) not in text, (it.id, t)
            assert _n(t) not in _n(it.reference)


def test_faktalternative0_im_text() -> None:
    for it in ITEMS:
        text = _n(it.meta["text"])
        for alts in it.spec["facts"]:
            assert _n(alts[0]) in text, (it.id, alts)
        assert re.search(r"\w", it.meta["text"])
