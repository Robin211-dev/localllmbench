import pytest

from llmbench.scorers import ModelOutput, Verdict, score


def run(text, **spec):
    return score("number", ModelOutput(text), {"target": 1234.5, **spec})


@pytest.mark.parametrize(
    "ans",
    [
        "1.234,5",
        "1234,5",
        "1 234,5",
        "1 234,5",
        "1 234,5",
        "€ 1.234,50",
        "1234.5",
        "1,234.5",
    ],
)
def test_correct_formats(ans):
    r = run(f"Antwort: {ans}")
    assert r.verdict is Verdict.CORRECT and r.extracted == pytest.approx(1234.5)


def test_markdown_and_last_line():
    assert run("Antwort: 1\n**Antwort:** 1.234,5").verdict is Verdict.CORRECT


def test_think_ignored():
    assert run("<think>Antwort: 5</think>Antwort: 1234,5").verdict is Verdict.CORRECT


def test_unicode_minus():
    r = score("number", ModelOutput("Antwort: −3"), {"target": -3})
    assert r.verdict is Verdict.CORRECT


def test_percent():
    out = ModelOutput("Antwort: 12,5 %")
    assert score("number", out, {"target": 12.5}).verdict is Verdict.CORRECT


def test_wrong():
    r = run("Antwort: 1234")
    assert r.verdict is Verdict.WRONG and r.points == 0


def test_german_thousands_not_decimal():
    out = ModelOutput("Antwort: 1.234")
    assert score("number", out, {"target": 1.234}).verdict is Verdict.WRONG


def test_abs_tol():
    assert run("Antwort: 1234", abs_tol=1).verdict is Verdict.CORRECT
    assert run("Antwort: 1230", abs_tol=1).verdict is Verdict.WRONG


def test_rel_tol():
    assert run("Antwort: 1240", rel_tol=0.01).verdict is Verdict.CORRECT
    assert run("Antwort: 1300", rel_tol=0.01).verdict is Verdict.WRONG


@pytest.mark.parametrize(
    "text",
    ["1234,5", "", "Antwort: viele", "Antwort: 3 und 4", "Antwort:", "Antwort: 1,2,3"],
)
def test_format_error(text):
    r = run(text)
    assert r.verdict is Verdict.FORMAT_ERROR and r.points == 0


@pytest.mark.parametrize(
    "spec", [{}, {"target": "x"}, {"target": 1, "foo": 2}, {"target": 1, "abs_tol": -1}]
)
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        score("number", ModelOutput("Antwort: 1"), spec)
