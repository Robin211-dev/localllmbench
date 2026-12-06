import pytest

from llmbench.scorers import ModelOutput, Verdict, score


def run(text, **spec):
    return score("exact", ModelOutput(text), {"targets": ["dass", "daß"], **spec})


@pytest.mark.parametrize(
    "text",
    ["Antwort: dass", "Antwort: DASS.", "**Antwort:** „daß“", "Antwort: x\nAntwort: dass"],
)
def test_correct(text):
    assert run(text).verdict is Verdict.CORRECT


def test_wrong():
    assert run("Antwort: das").verdict is Verdict.WRONG


def test_empty_answer_is_wrong():
    assert run("Antwort:  ").verdict is Verdict.WRONG


@pytest.mark.parametrize("text", ["dass", ""])
def test_format_error(text):
    assert run(text).verdict is Verdict.FORMAT_ERROR


def test_umlauts_strict_by_default():
    spec = {"targets": ["Müller"]}
    assert score("exact", ModelOutput("Antwort: Mueller"), spec).verdict is Verdict.WRONG
    spec["fold_umlauts"] = True
    assert score("exact", ModelOutput("Antwort: Mueller"), spec).verdict is Verdict.CORRECT


def test_think_ignored():
    assert run("<think>Antwort: dass</think>Antwort: das").verdict is Verdict.WRONG


@pytest.mark.parametrize("spec", [{}, {"targets": []}, {"targets": ["a"], "q": 1}])
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        score("exact", ModelOutput("Antwort: a"), spec)
