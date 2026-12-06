import pytest

from llmbench.scorers import ModelOutput, Verdict, score

SPEC = {
    "fields": {
        "name": {"type": "str", "value": "Müller"},
        "betrag": {"type": "number", "value": 1234.5, "abs_tol": 0.01},
        "datum": {"type": "date", "value": "2026-12-06"},
        "bezahlt": {"type": "bool", "value": True},
        "notiz": {"type": "null"},
    }
}
GOOD = '{"name": "müller", "betrag": 1234.5, "datum": "6.12.2026", "bezahlt": true, "notiz": null}'


def run(text, spec=SPEC):
    return score("json_fields", ModelOutput(text), spec)


def test_bare_json():
    r = run(GOOD)
    assert r.verdict is Verdict.CORRECT and r.points == 1


def test_fenced_json():
    assert run(f"Hier:\n```json\n{GOOD}\n```\nFertig").verdict is Verdict.CORRECT


def test_json_with_surrounding_text_and_nested_braces():
    text = 'Ergebnis: {"name": "Müller", "x": {"a": "}"}, "betrag": "1.234,5", ' + (
        '"datum": "2026-12-06", "bezahlt": true, "notiz": null} Ende {"name": "z"}'
    )
    assert run(text).verdict is Verdict.CORRECT


def test_fence_wins_over_bare():
    text = '{"name": "falsch"}\n```json\n' + GOOD + "\n```"
    assert run(text).verdict is Verdict.CORRECT


def test_number_as_german_string():
    text = GOOD.replace("1234.5", '"1.234,50"')
    assert run(text).verdict is Verdict.CORRECT


def test_partial_points():
    text = GOOD.replace("true", "false").replace("müller", "Meier")
    r = run(text)
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(0.6)
    assert "name" in r.detail and "bezahlt" in r.detail


def test_missing_key_counts_wrong():
    r = run('{"name": "Müller"}')
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(0.2)


def test_null_field_requires_null_present():
    text = GOOD.replace(', "notiz": null', "")
    assert run(text).verdict is Verdict.WRONG


def test_number_tolerance():
    assert run(GOOD.replace("1234.5", "1234.505")).verdict is Verdict.CORRECT
    assert run(GOOD.replace("1234.5", "1235")).verdict is Verdict.WRONG


@pytest.mark.parametrize("bad", ['"abc"', "true", "[1]", "null"])
def test_wrong_types_are_wrong(bad):
    spec = {"fields": {"v": {"type": "number", "value": 1}}}
    assert run(f'{{"v": {bad}}}', spec).verdict is Verdict.WRONG


def test_bool_not_number_and_str_not_bool():
    assert run('{"v": true}', {"fields": {"v": {"type": "number", "value": 1}}}).points == 0
    assert run('{"v": "true"}', {"fields": {"v": {"type": "bool", "value": True}}}).points == 0
    assert run('{"v": 5}', {"fields": {"v": {"type": "str", "value": "5"}}}).points == 0
    assert run('{"v": 5}', {"fields": {"v": {"type": "date", "value": "2026-12-06"}}}).points == 0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "kein json",
        '{"name": "Müller"',
        '{"name": Müller}',
        "```json\n{kaputt}\n```",
        "```json\n[1, 2]\n```",
        "[1, 2]",
        '<think>{"name": "Müller"}</think>',
    ],
)
def test_format_error(text):
    r = run(text)
    assert r.verdict is Verdict.FORMAT_ERROR and r.points == 0


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"fields": {}},
        {"fields": {"a": {"type": "number", "value": "x"}}},
        {"fields": {"a": {"type": "date", "value": "kein Datum"}}},
        {"fields": {"a": {"type": "bool", "value": 1}}},
        {"fields": {"a": {"type": "null", "value": 1}}},
        {"fields": {"a": {"type": "other", "value": 1}}},
        {"fields": {"a": {"type": "str", "value": "x", "zz": 1}}},
    ],
)
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        run("{}", spec)


def test_escaped_quote_and_brace_in_string():
    spec = {"fields": {"s": {"type": "str", "value": 'a "} b'}}}
    assert run(r'Text {"s": "a \"} b"} Ende', spec).verdict is Verdict.CORRECT
