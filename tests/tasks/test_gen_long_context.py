import re

import pytest

from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import Item, check_reference
from llmbench.tasks.gen import long_context

SEEDS = [1, 2, 3]
N = 30
_CACHE: dict[int, list[Item]] = {}


def _items(seed: int) -> list[Item]:
    if seed not in _CACHE:
        _CACHE[seed] = long_context.generate(seed, N)
    return _CACHE[seed]


def _all() -> list[Item]:
    return [it for s in SEEDS for it in _items(s)]


def _verdict(item: Item, content: str) -> Verdict:
    return item.score(ModelOutput(content=content)).verdict


def _occurs(text: str, tok: str) -> int:
    return len(re.findall(rf"(?<![\d.]){re.escape(tok)}(?![\d])", text))


def test_determinismus() -> None:
    a = long_context.generate(7, 10)
    b = long_context.generate(7, 10)
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]
    assert [x.id for x in a] != [x.id for x in long_context.generate(8, 10)] or a[0].prompt != (
        long_context.generate(8, 10)[0].prompt
    )


def test_verteilung_und_ids() -> None:
    items = _items(1)
    assert len({it.id for it in _all()}) == len(_all())
    for lvl in long_context.LEVELS:
        assert sum(it.meta["target_tokens"] == lvl for it in items) == N // 5
    assert {it.subtype for it in items} == set(long_context.SUBTYPES)
    assert all(it.area == "long_context" for it in items)


@pytest.mark.parametrize("seed", SEEDS)
def test_referenz_korrekt_und_ablenker_falsch(seed: int) -> None:
    for it in _items(seed):
        check_reference(it)
        for d in it.meta["distractors"]:
            assert _verdict(it, f"Antwort: {d}") is Verdict.WRONG, it.id
        assert _verdict(it, "Ich weiß es nicht.") is not Verdict.CORRECT


def test_loesung_kommt_genau_einmal_vor() -> None:
    for it in _all():
        p = it.prompt
        ans = it.meta["answer"]
        assert _occurs(p, ans.removesuffix(" €")) == 1, (it.id, ans)
        # Schlüsselwörter nur in Nadelsätzen und Frage
        facts = it.meta["facts"]
        for kw in long_context.KEYWORDS:
            expected = sum(f.count(kw) for f in facts) + p.rsplit("Frage:", 1)[1].count(kw)
            assert p.count(kw) == expected, (it.id, kw)
        for f in facts:
            assert p.count(f) == 1, it.id
        if it.subtype == "nadel":
            assert p.count("Zugangscode") == 2  # Nadel + Frage
        if it.subtype == "mehrere_nadeln":
            assert p.count("Zugangscode für Lager") == 4  # 3 Nadeln + Frage
            for d in it.meta["distractors"]:
                assert _occurs(p, d) == 1
        if it.subtype == "mehrschritt":
            assert p.count("leitet das Projekt") == 2
            assert len(facts) == 4
            # nur ein Satz liefert den Ablenker-Wert, der nicht die Antwort ist
            for d in it.meta["distractors"]:
                assert d != ans
                assert _occurs(p, d.removesuffix(" €")) == 1


def test_laenge_und_tiefe() -> None:
    for it in _all():
        assert abs(len(it.prompt) - it.meta["chars"]) <= 0.10 * it.meta["chars"], it.id
        assert it.meta["chars"] == round(it.meta["target_tokens"] * 3.3)
        assert 10 <= it.meta["depth"] <= 90
        assert it.prompt.rstrip().endswith("an.")
        assert "Antwort: …" in it.prompt


def test_tiefe_gestreut() -> None:
    depths = [it.meta["depth"] for it in _all()]
    assert len(set(depths)) > 30
    assert min(depths) <= 25 and max(depths) >= 75
    assert len({d // 10 for d in depths}) >= 7


def test_nadeltiefe_stimmt_ungefaehr() -> None:
    for it in _all():
        if it.subtype != "nadel" or it.meta["chars"] < 8000:
            continue
        pos = it.prompt.index(it.meta["facts"][0]) / len(it.prompt)
        assert abs(pos - it.meta["depth"] / 100) < 0.08, it.id
