import pytest

from llmbench.scorers import ModelOutput, Verdict, score


def call(name, args):
    return {"function": {"name": name, "arguments": args}}


def run(calls, expected, **spec):
    out = ModelOutput("", tool_calls=calls)
    return score("tool_ast", out, {"expected": expected, **spec})


EXP = [{"name": "wetter", "args": {"ort": "Köln", "tage": 3}}]


def test_exact_match():
    r = run([call("wetter", {"ort": "Köln", "tage": 3})], EXP)
    assert r.verdict is Verdict.CORRECT and r.points == 1


def test_args_as_json_string():
    assert run([call("wetter", '{"ort": "köln", "tage": 3}')], EXP).verdict is Verdict.CORRECT


def test_string_normalized():
    assert run([call("wetter", {"ort": " **KÖLN** ", "tage": 3})], EXP).verdict is Verdict.CORRECT


@pytest.mark.parametrize("val", [3, 3.0, "3", "3,0"])
def test_numbers_numeric(val):
    assert run([call("wetter", {"ort": "Köln", "tage": val})], EXP).verdict is Verdict.CORRECT


def test_german_number_string():
    exp = [{"name": "zahle", "args": {"betrag": 12.5}}]
    assert run([call("zahle", {"betrag": "12,5"})], exp).verdict is Verdict.CORRECT
    assert run([call("zahle", {"betrag": 12.6})], exp).verdict is Verdict.WRONG


def test_bool_not_number():
    exp = [{"name": "f", "args": {"x": True}}]
    assert run([call("f", {"x": True})], exp).verdict is Verdict.CORRECT
    assert run([call("f", {"x": 1})], exp).verdict is Verdict.WRONG
    exp = [{"name": "f", "args": {"x": 1}}]
    assert run([call("f", {"x": True})], exp).verdict is Verdict.WRONG


def test_none_and_other_types():
    exp = [{"name": "f", "args": {"x": None}}]
    assert run([call("f", {"x": None})], exp).verdict is Verdict.CORRECT
    assert run([call("f", {"x": "a"})], exp).verdict is Verdict.WRONG
    exp = [{"name": "f", "args": {"x": "5"}}]
    assert run([call("f", {"x": 5})], exp).verdict is Verdict.WRONG
    exp = [{"name": "f", "args": {"x": 5}}]
    assert run([call("f", {"x": [5]})], exp).verdict is Verdict.WRONG
    assert run([call("f", {"x": "fünf"})], exp).verdict is Verdict.WRONG


def test_wrong_value_and_name():
    assert run([call("wetter", {"ort": "Bonn", "tage": 3})], EXP).verdict is Verdict.WRONG
    assert run([call("klima", {"ort": "Köln", "tage": 3})], EXP).verdict is Verdict.WRONG


def test_extra_and_missing_args():
    extra = call("wetter", {"ort": "Köln", "tage": 3, "einheit": "C"})
    assert run([extra], EXP).verdict is Verdict.WRONG
    assert run([extra], EXP, allow_extra_args=True).verdict is Verdict.CORRECT
    missing = call("wetter", {"ort": "Köln"})
    assert run([missing], EXP, allow_extra_args=True).verdict is Verdict.WRONG


def test_nested_and_lists():
    exp = [{"name": "f", "args": {"liste": ["a", 2], "d": {"k": "V", "z": [1, {"q": "x"}]}}}]
    ok = call("f", {"liste": ["A", "2"], "d": {"k": "v", "z": [1, {"q": "X"}]}})
    assert run([ok], exp).verdict is Verdict.CORRECT
    assert run([call("f", {"liste": ["a"], "d": {}})], exp).verdict is Verdict.WRONG
    assert run([call("f", {"liste": ["a", 2], "d": "x"})], exp).verdict is Verdict.WRONG
    assert (
        run([call("f", {"liste": ["a", 2], "d": {"k": "v", "z": [1, {"q": "y"}]}})], exp).points
        == 0
    )
    nested_extra = call("f", {"liste": ["a", 2], "d": {"k": "v", "z": [1, {"q": "x"}], "e": 1}})
    assert run([nested_extra], exp).verdict is Verdict.WRONG
    assert run([nested_extra], exp, allow_extra_args=True).verdict is Verdict.CORRECT


TWO = [{"name": "a", "args": {"x": 1}}, {"name": "b", "args": {"y": 2}}]


def test_order_free():
    r = run([call("b", {"y": 2}), call("a", {"x": 1})], TWO)
    assert r.verdict is Verdict.CORRECT


def test_order_matters():
    swapped = [call("b", {"y": 2}), call("a", {"x": 1})]
    r = run(swapped, TWO, order_matters=True)
    assert r.verdict is Verdict.WRONG and r.points == 0
    assert run([call("a", {"x": 1}), call("b", {"y": 2})], TWO, order_matters=True).points == 1


def test_partial_points():
    r = run([call("a", {"x": 1}), call("b", {"y": 9})], TWO)
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(0.5)


def test_count_mismatch():
    r = run([call("a", {"x": 1})], TWO)
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(0.5)
    r = run([call("a", {"x": 1}), call("b", {"y": 2}), call("c", {})], TWO)
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(2 / 3)
    assert "3 Aufrufe statt 2" in r.detail


def test_duplicate_calls_use_each_once():
    exp = [{"name": "a", "args": {"x": 1}}, {"name": "a", "args": {"x": 1}}]
    assert run([call("a", {"x": 1})], exp).points == pytest.approx(0.5)
    assert run([call("a", {"x": 1}), call("a", {"x": 1})], exp).verdict is Verdict.CORRECT


def test_no_call_expected():
    assert run([], []).verdict is Verdict.CORRECT
    r = run([call("a", {})], [])
    assert r.verdict is Verdict.WRONG and r.points == 0


def test_no_call_made_but_expected():
    r = run([], EXP)
    assert r.verdict is Verdict.WRONG and r.points == 0


def test_expected_without_args_means_empty():
    exp = [{"name": "ping"}]
    assert run([call("ping", {})], exp).verdict is Verdict.CORRECT
    assert run([call("ping", {"a": 1})], exp).verdict is Verdict.WRONG


@pytest.mark.parametrize(
    "calls",
    [
        [call("wetter", "{kaputt")],
        [call("wetter", "")],
        [call("wetter", "[1, 2]")],
        [call("wetter", 5)],
        [{"function": {"arguments": {}}}],
        [{"name": "wetter"}],
        [{"function": "wetter"}],
        ["wetter"],
    ],
)
def test_format_errors(calls):
    r = run(calls, EXP)
    assert r.verdict is Verdict.FORMAT_ERROR and r.points == 0


def test_content_text_is_not_a_tool_call():
    out = ModelOutput('{"name": "wetter", "arguments": {}}')
    assert score("tool_ast", out, {"expected": EXP}).verdict is Verdict.WRONG


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"expected": [{"args": {}}]},
        {"expected": [{"name": "a", "x": 1}]},
        {"expected": [], "q": 1},
    ],
)
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        score("tool_ast", ModelOutput(""), spec)
