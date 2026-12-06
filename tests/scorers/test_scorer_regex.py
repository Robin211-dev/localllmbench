import pytest

from llmbench.scorers import ModelOutput, Verdict, score


def run(text, **spec):
    return score("regex", ModelOutput(text), {"pattern": r"\d{3}", **spec})


def test_match_and_nomatch():
    assert run("Zahl 123").verdict is Verdict.CORRECT
    assert run("Zahl 12").verdict is Verdict.WRONG


def test_should_not_match():
    assert run("Zahl 12", should_match=False).verdict is Verdict.CORRECT
    assert run("Zahl 123", should_match=False).verdict is Verdict.WRONG


def test_flags():
    assert run("HALLO", pattern="hallo").verdict is Verdict.WRONG
    assert run("HALLO", pattern="hallo", flags="i").verdict is Verdict.CORRECT
    assert run("a\nb", pattern="^b$", flags="m").verdict is Verdict.CORRECT
    assert run("a\nb", pattern="a.b").verdict is Verdict.WRONG
    assert run("a\nb", pattern="a.b", flags="s").verdict is Verdict.CORRECT


def test_on_answer():
    assert run("123\nAntwort: 45", on="answer").verdict is Verdict.WRONG
    assert run("Antwort: 456", on="answer").verdict is Verdict.CORRECT


def test_on_answer_missing_marker():
    assert run("456", on="answer").verdict is Verdict.FORMAT_ERROR


def test_think_ignored():
    assert run("<think>123</think>nichts").verdict is Verdict.WRONG


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"pattern": "("},
        {"pattern": "a", "flags": "x"},
        {"pattern": "a", "on": "foo"},
        {"pattern": "a", "z": 1},
    ],
)
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        score("regex", ModelOutput("a"), spec)
