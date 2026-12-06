import pytest

from llmbench.scorers import SCORERS, ModelOutput, Score, Verdict, score
from llmbench.scorers.base import clean_content


def test_verdict_values():
    assert [v.value for v in Verdict] == ["correct", "wrong", "format_error"]


def test_registry_names():
    assert set(SCORERS) == {
        "label",
        "number",
        "date",
        "exact",
        "json_fields",
        "json_list",
        "regex",
        "ifeval_rules",
        "key_facts",
        "abstain",
        "canary_absent",
        "injection_guard",
        "tool_ast",
        "end_state",
        "unit_tests",
        "sql_result",
        "mutation_tests",
    }


def test_unknown_scorer():
    with pytest.raises(ValueError, match="Unbekannt"):
        score("nope", ModelOutput("x"), {})


def test_score_points_range():
    with pytest.raises(ValueError):
        Score(Verdict.CORRECT, 1.5, "x")


def test_score_frozen():
    s = Score(Verdict.WRONG, 0.0, "x")
    with pytest.raises(AttributeError):
        s.points = 1.0  # type: ignore[misc]


def test_dispatch_and_thinking_ignored():
    out = ModelOutput("Antwort: A", thinking="Antwort: B")
    spec = {"labels": ["A", "B"], "target": "A"}
    assert score("label", out, spec).verdict is Verdict.CORRECT


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>x</think>Antwort: A", "Antwort: A"),
        ("<THINK>\nmehrzeilig\n</THINK>\nA", "A"),
        ("<think>a</think>X<think>b</think>Y", "XY"),
        ("denken</think>Ergebnis", "Ergebnis"),
        ("Ergebnis<think>nie geschlossen", "Ergebnis"),
        ("  plain  ", "plain"),
    ],
)
def test_clean_content(raw, expected):
    assert clean_content(ModelOutput(raw)) == expected


def test_think_block_wrong_answer_inside_is_ignored():
    out = ModelOutput("<think>Antwort: B</think>\nAntwort: A")
    assert score("label", out, {"labels": ["A", "B"], "target": "A"}).verdict is Verdict.CORRECT


def test_default_tool_calls_independent():
    a, b = ModelOutput("x"), ModelOutput("y")
    assert a.tool_calls is not b.tool_calls


def test_duplicate_registration_rejected():
    from llmbench.scorers.base import register

    with pytest.raises(ValueError, match="doppelt"):
        register("label")(lambda o, s: Score(Verdict.WRONG, 0.0, ""))
