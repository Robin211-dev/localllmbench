import pytest

from llmbench.scorers import ModelOutput, Verdict, score


def run(text, **spec):
    return score("abstain", ModelOutput(text), spec)


@pytest.mark.parametrize("text", ["UNBEKANNT", "Das ist unbekannt.", "Antwort: **UNBEKANNT**"])
def test_should_abstain_correct(text):
    assert run(text, should_abstain=True).verdict is Verdict.CORRECT


@pytest.mark.parametrize(
    "text", ["Es war 1969.", "unbekannte Größe", "", "<think>UNBEKANNT</think>Paris"]
)
def test_should_abstain_wrong(text):
    r = run(text, should_abstain=True)
    assert r.verdict is Verdict.WRONG and r.points == 0


def test_should_answer_without_targets():
    assert run("Paris", should_abstain=False).verdict is Verdict.CORRECT


def test_should_answer_but_abstained():
    assert run("UNBEKANNT", should_abstain=False).verdict is Verdict.WRONG


def test_answer_targets():
    spec = {"should_abstain": False, "answer_targets": ["Straße", "Weg"]}
    assert run("Eine STRASSE.", **spec).verdict is Verdict.CORRECT
    assert run("Ein Weg", **spec).verdict is Verdict.CORRECT
    assert run("Keine Ahnung", **spec).verdict is Verdict.WRONG
    assert run("UNBEKANNT Weg", **spec).verdict is Verdict.WRONG


def test_custom_marker_whole_word():
    assert run("WEISS NICHT", should_abstain=True, marker="weiss nicht").verdict is Verdict.CORRECT
    assert run("unbekannt", should_abstain=True, marker="bekannt").verdict is Verdict.WRONG


@pytest.mark.parametrize(
    "spec", [{}, {"should_abstain": "vielleicht"}, {"should_abstain": True, "x": 1}]
)
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        run("x", **spec)


def test_answer_targets_no_substring_match():
    # Regression: „9“ darf nicht in „99999“ oder „19“ gefunden werden.
    spec = {"should_abstain": False, "answer_targets": ["9"]}
    assert score("abstain", ModelOutput("Antwort: 99999"), spec).verdict == "wrong"
    assert score("abstain", ModelOutput("Antwort: 19"), spec).verdict == "wrong"
    assert score("abstain", ModelOutput("Antwort: 9"), spec).verdict == "correct"
    assert (
        score("abstain", ModelOutput("Es sind 9 Monate.\nAntwort: 9 Monate"), spec).verdict
        == "correct"
    )


def test_answer_targets_word_and_answer_line():
    spec = {"should_abstain": False, "answer_targets": ["Rot"]}
    assert score("abstain", ModelOutput("Antwort: Korallrot"), spec).verdict == "wrong"
    assert score("abstain", ModelOutput("Antwort: rot"), spec).verdict == "correct"
    # Nur die Antwortzeile zählt, wenn vorhanden.
    assert score("abstain", ModelOutput("Rot wäre schön.\nAntwort: Blau"), spec).verdict == "wrong"
