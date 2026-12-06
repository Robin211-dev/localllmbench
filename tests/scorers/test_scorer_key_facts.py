import pytest

from llmbench.scorers import ModelOutput, Verdict, score

SPEC = {"facts": [["Bundesstraße", "B 1"], ["Köln"], ["1990"]], "traps": ["Berlin"]}


def run(text, **over):
    return score("key_facts", ModelOutput(text), {**SPEC, **over})


def test_all_facts():
    r = run("In Köln, seit 1990 an der Bundesstrasse.")
    assert r.verdict is Verdict.CORRECT and r.points == 1


def test_alternative_matches():
    assert run("Die B 1 in KOELN von 1990").verdict is Verdict.CORRECT


def test_markdown_in_content():
    assert run("**Köln** ist `1990` gebaut an der **Bundesstraße**").verdict is Verdict.CORRECT


def test_missing_fact_recall_points():
    r = run("Köln und 1990")
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(2 / 3)
    assert "Bundesstraße" in r.detail


def test_min_recall_allows_partial():
    r = run("Köln und 1990", min_recall=0.6)
    assert r.verdict is Verdict.CORRECT and r.points == pytest.approx(2 / 3)


def test_trap_makes_wrong_even_with_full_recall():
    r = run("Köln 1990 Bundesstraße, nicht Berlin")
    assert r.verdict is Verdict.WRONG and r.points == 1 and "Berlin" in r.detail


def test_max_words():
    text = "Köln 1990 Bundesstraße"
    assert run(text, max_words=3).verdict is Verdict.CORRECT
    r = run(text, max_words=2)
    assert r.verdict is Verdict.WRONG and "Wörter" in r.detail


def test_think_ignored():
    assert run("<think>Köln 1990 Bundesstraße</think>nix").verdict is Verdict.WRONG
    assert run("<think>Berlin</think>Köln 1990 Bundesstraße").verdict is Verdict.CORRECT


@pytest.mark.parametrize("text", ["", "  \n", "<think>x</think>"])
def test_empty_format_error(text):
    r = run(text)
    assert r.verdict is Verdict.FORMAT_ERROR and r.points == 0


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"facts": []},
        {"facts": [[]]},
        {"facts": [["a"]], "min_recall": 1.5},
        {"facts": [["a"]], "max_words": -1},
        {"facts": [["a"]], "x": 1},
        {"facts": ["a"]},
    ],
)
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        score("key_facts", ModelOutput("a"), spec)
