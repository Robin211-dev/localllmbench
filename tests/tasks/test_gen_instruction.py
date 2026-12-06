from typing import Any

import pytest

from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.scorers.ifeval_rules import count_words
from llmbench.tasks.base import Item, check_reference
from llmbench.tasks.gen import instruction

SEEDS = [1, 2, 3, 4, 5]


def _verdict(item: Item, content: str) -> Verdict:
    verdict: Verdict = item.score(ModelOutput(content=content)).verdict
    return verdict


def _violate(rule: dict[str, Any], text: str) -> str:
    """Erzeugt aus der Referenz einen Text, der genau diese Regel verletzt."""
    t = rule["type"]
    if t == "max_words":
        return text + " Dazu" + " mehr" * int(rule["n"])
    if t == "exact_bullets":
        return text + "\n- ein zusätzlicher Punkt"
    if t == "must_include":
        return text.replace(rule["words"][0], "Dingsda")
    if t == "must_exclude":
        return text + f" Noch {rule['words'][0]}."
    if t == "starts_with":
        return "Moin! " + text
    if t == "ends_with":
        return text + " Ende"
    if t == "no_char":
        return text + " " + str(rule["char"])
    if t == "paragraphs":
        return text + "\n\nNoch ein Absatz."
    if t == "max_sentences":
        return text + " Eins. Zwei. Drei. Vier. Fünf. Sechs."
    raise AssertionError(t)


def test_area_and_topics() -> None:
    assert instruction.AREA == "instruction"
    assert len(set(instruction.TOPICS)) >= 40


def test_determinism() -> None:
    assert instruction.generate(1, 20) == instruction.generate(1, 20)
    assert instruction.generate(1, 20) != instruction.generate(2, 20)


@pytest.mark.parametrize("seed", SEEDS)
def test_items_valid(seed: int) -> None:
    items = instruction.generate(seed, 60)
    assert len(items) == 60
    assert len({it.id for it in items}) == 60
    assert len({it.content_hash() for it in items}) == 60
    for it in items:
        check_reference(it)
        assert it.area == "instruction"
        assert it.scorer == "ifeval_rules"
        assert 2 <= len(it.spec["rules"]) <= 3
        assert it.meta["topic"] in it.prompt
        assert len({r["type"] for r in it.spec["rules"]}) == len(it.spec["rules"])
        assert count_words(it.reference) > 0


@pytest.mark.parametrize("seed", SEEDS)
def test_perturbation_violates_rule(seed: int) -> None:
    for it in instruction.generate(seed, 60):
        for rule in it.spec["rules"]:
            bad = _violate(rule, it.reference)
            assert _verdict(it, bad) is Verdict.WRONG, (it.id, rule)


def test_format_error_on_empty() -> None:
    it = instruction.generate(1, 1)[0]
    assert _verdict(it, "") is Verdict.FORMAT_ERROR
    assert _verdict(it, "   ") is Verdict.FORMAT_ERROR


def test_rule_kinds_covered() -> None:
    kinds = {
        r["type"] for s in SEEDS for it in instruction.generate(s, 60) for r in it.spec["rules"]
    }
    assert kinds == set(instruction.KINDS)


def test_prompt_mentions_each_rule() -> None:
    for it in instruction.generate(3, 30):
        assert it.prompt.count("\n- ") >= len(it.spec["rules"])
