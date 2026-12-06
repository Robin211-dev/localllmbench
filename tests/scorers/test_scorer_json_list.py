import json

import pytest

from llmbench.scorers import ModelOutput, Verdict, score

ITEMS = [
    {
        "name": {"type": "str", "value": "Anna Albers"},
        "stadt": {"type": "str", "value": "Kassel"},
        "alter": {"type": "number", "value": 30},
    },
    {
        "name": {"type": "str", "value": "Ben Brandt"},
        "stadt": {"type": "str", "value": "Jena"},
        "alter": {"type": "number", "value": 41},
    },
]
SPEC = {"items": ITEMS, "order_matters": True}
A = {"name": "Anna Albers", "stadt": "Kassel", "alter": 30}
B = {"name": "Ben Brandt", "stadt": "Jena", "alter": 41}


def run(text, spec=SPEC):
    return score("json_list", ModelOutput(text), spec)


def dump(x):
    return json.dumps(x, ensure_ascii=False)


def test_correct_bare():
    r = run(dump([A, B]))
    assert r.verdict is Verdict.CORRECT and r.points == 1


def test_correct_fenced_and_surrounded():
    assert run(f"Bitte:\n```json\n{dump([A, B])}\n```\nFertig").verdict is Verdict.CORRECT
    assert run(f"Antwort: {dump([A, B])} Ende").verdict is Verdict.CORRECT


def test_plain_fence_without_language():
    assert run(f"```\n{dump([A, B])}\n```").verdict is Verdict.CORRECT


def test_number_as_string_and_str_normalised():
    b = dict(B, alter="41", name="ben  brandt")
    assert run(dump([A, b])).verdict is Verdict.CORRECT


def test_swapped_order_wrong_when_ordered():
    r = run(dump([B, A]))
    assert r.verdict is Verdict.WRONG and r.points == 0.0


def test_swapped_order_ok_when_unordered():
    spec = {"items": ITEMS, "order_matters": False}
    assert run(dump([B, A]), spec).verdict is Verdict.CORRECT


def test_wrong_age_partial_points():
    r = run(dump([A, dict(B, alter=42)]))
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(5 / 6)


def test_wrong_age_unordered():
    spec = {"items": ITEMS, "order_matters": False}
    r = run(dump([dict(B, alter=42), A]), spec)
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(5 / 6)


def test_missing_element():
    r = run(dump([A]))
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(0.5)


def test_extra_element():
    r = run(dump([A, B, {"name": "X", "stadt": "Y", "alter": 1}]))
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(6 / 9)


def test_extra_element_unordered():
    spec = {"items": ITEMS, "order_matters": False}
    r = run(dump([{"name": "X", "stadt": "Y", "alter": 1}, B, A]), spec)
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(6 / 9)


def test_missing_field():
    r = run(dump([A, {"name": "Ben Brandt", "stadt": "Jena"}]))
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(5 / 6)


def test_empty_array_wrong():
    r = run("[]")
    assert r.verdict is Verdict.WRONG and r.points == 0.0


def test_broken_json_is_format_error():
    assert run('[{"name": "Anna Albers", ').verdict is Verdict.FORMAT_ERROR
    assert run('```json\n[{"name": }]\n```').verdict is Verdict.FORMAT_ERROR


def test_object_instead_of_array():
    assert run(dump(A)).verdict is Verdict.FORMAT_ERROR
    assert run("```json\n" + dump(A) + "\n```").verdict is Verdict.FORMAT_ERROR


def test_no_json_and_empty():
    assert run("Das weiß ich nicht.").verdict is Verdict.FORMAT_ERROR
    assert run("").verdict is Verdict.FORMAT_ERROR


def test_non_object_element():
    assert run(dump([A, "Ben"])).verdict is Verdict.FORMAT_ERROR
    assert run(dump([A, [1]])).verdict is Verdict.FORMAT_ERROR


def test_brackets_inside_strings():
    spec = {"items": [{"x": {"type": "str", "value": "a]b"}}]}
    assert run('Hier: [{"x": "a]b"}] Ende', spec).verdict is Verdict.CORRECT


def test_spec_validation():
    with pytest.raises(ValueError):
        run("[]", {"items": []})
    with pytest.raises(ValueError):
        run("[]", {"items": [{}]})
    with pytest.raises(ValueError):
        run("[]", {"items": ITEMS, "extra": 1})
    with pytest.raises(ValueError):
        run("[]", {"items": [{"a": {"type": "number", "value": "x"}}]})
