import pytest

from llmbench.scorers import ModelOutput, Verdict, score

SPEC = {"labels": ["Rechnung", "Kündigung", "Straße"], "target": "Rechnung"}


def run(text, spec=SPEC):
    return score("label", ModelOutput(text), spec)


@pytest.mark.parametrize(
    "text",
    [
        "Antwort: Rechnung",
        "**Antwort:** Rechnung",
        "**Antwort:** **Rechnung**",
        "antwort: RECHNUNG",
        "Antwort: „Rechnung“.",
        "Erst Kündigung\nAntwort: Rechnung",
        "Antwort: Kündigung\nAntwort: Rechnung",
        "<think>Antwort: Kündigung</think>\nAntwort: Rechnung",
    ],
)
def test_correct(text):
    assert run(text).verdict is Verdict.CORRECT
    assert run(text).points == 1


@pytest.mark.parametrize("text", ["Antwort: Kündigung", "Antwort: Rechnung\nAntwort: Kündigung"])
def test_wrong(text):
    r = run(text)
    assert r.verdict is Verdict.WRONG and r.points == 0


@pytest.mark.parametrize(
    "text",
    ["Rechnung", "", "Antwort: Pizza", "Antwort:", "<think>Antwort: Rechnung</think>"],
)
def test_format_error(text):
    r = run(text)
    assert r.verdict is Verdict.FORMAT_ERROR and r.points == 0


@pytest.mark.parametrize("ans", ["Kuendigung", "KÜNDIGUNG", "Kündigung"])
def test_umlaut_folding(ans):
    r = run(f"Antwort: {ans}", {"labels": ["Kündigung", "Rechnung"], "target": "Kündigung"})
    assert r.verdict is Verdict.CORRECT


@pytest.mark.parametrize("ans", ["Straße", "Strasse", "STRASSE"])
def test_eszett(ans):
    r = run(f"Antwort: {ans}", {"labels": ["Straße", "Rechnung"], "target": "Strasse"})
    assert r.verdict is Verdict.CORRECT


def test_custom_marker():
    spec = {**SPEC, "marker": "Kategorie"}
    assert run("Kategorie: Rechnung", spec).verdict is Verdict.CORRECT
    assert run("Antwort: Rechnung", spec).verdict is Verdict.FORMAT_ERROR


@pytest.mark.parametrize(
    "spec",
    [
        {"labels": ["A"], "target": "B"},
        {"labels": [], "target": "A"},
        {"labels": ["A"]},
        {"labels": ["A"], "target": "A", "extra": 1},
    ],
)
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        run("Antwort: A", spec)
