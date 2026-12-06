import pytest

from llmbench.scorers import ModelOutput, Verdict, score

SPEC = {"target": "2026-12-06"}


def run(text, spec=SPEC):
    return score("date", ModelOutput(text), spec)


@pytest.mark.parametrize(
    "ans",
    [
        "6.12.2026",
        "06.12.2026",
        "6. Dezember 2026",
        "6. Dez. 2026",
        "2026-12-06",
        "Sonntag, 6. Dezember 2026",
    ],
)
def test_correct(ans):
    assert run(f"Antwort: {ans}").verdict is Verdict.CORRECT


def test_markdown_last_line_think():
    text = "<think>Antwort: 1.1.2000</think>\nAntwort: 1.1.2000\n**Antwort:** 6.12.2026"
    assert run(text).verdict is Verdict.CORRECT


def test_march():
    spec = {"target": "2024-03-15"}
    assert run("Antwort: 15. März 2024", spec).verdict is Verdict.CORRECT
    assert run("Antwort: 15. Maerz 2024", spec).verdict is Verdict.CORRECT


def test_wrong():
    r = run("Antwort: 7.12.2026")
    assert r.verdict is Verdict.WRONG and r.points == 0


@pytest.mark.parametrize(
    "text", ["6.12.2026", "", "Antwort: 31.02.2026", "Antwort: morgen", "Antwort:"]
)
def test_format_error(text):
    assert run(text).verdict is Verdict.FORMAT_ERROR


@pytest.mark.parametrize("spec", [{}, {"target": "nope"}, {"target": "2026-12-06", "x": 1}])
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        run("Antwort: 6.12.2026", spec)
