import pytest

from llmbench.scorers import ModelOutput, Verdict, score, score_state

EXP = {"dateien": {"a.txt": "hallo", "b.txt": "welt"}, "anzahl": 2, "tags": ["x", "y"]}


def test_equal():
    r = score_state(EXP, EXP)
    assert r.verdict is Verdict.CORRECT and r.points == 1


def test_key_order_irrelevant():
    act = {"tags": ["x", "y"], "anzahl": 2, "dateien": {"b.txt": "welt", "a.txt": "hallo"}}
    assert score_state(act, EXP).verdict is Verdict.CORRECT


def test_partial():
    act = {"dateien": {"a.txt": "hallo", "b.txt": "falsch"}, "anzahl": 2, "tags": ["x", "y"]}
    r = score_state(act, EXP)
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(4 / 5)
    assert "dateien/b.txt" in r.detail


def test_missing_leaf():
    act = {"dateien": {"a.txt": "hallo"}, "anzahl": 2, "tags": ["x", "y"]}
    r = score_state(act, EXP)
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(4 / 5)


def test_extra_leaf_counts_as_error():
    act = {**EXP, "dateien": {**EXP["dateien"], "c.txt": "neu"}}
    r = score_state(act, EXP)
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(5 / 6)


def test_list_differences():
    act = {**EXP, "tags": ["x"]}
    assert score_state(act, EXP).points == pytest.approx(4 / 5)
    act = {**EXP, "tags": ["y", "x"]}
    assert score_state(act, EXP).points == pytest.approx(3 / 5)


def test_numbers_and_bools():
    assert score_state({"a": 2.0}, {"a": 2}).verdict is Verdict.CORRECT
    assert score_state({"a": True}, {"a": 1}).verdict is Verdict.WRONG
    assert score_state({"a": 1}, {"a": True}).verdict is Verdict.WRONG
    assert score_state({"a": True}, {"a": True}).verdict is Verdict.CORRECT


def test_empty_containers():
    assert score_state({}, {}).verdict is Verdict.CORRECT
    assert score_state({"a": {}}, {"a": {}}).verdict is Verdict.CORRECT
    assert score_state({"a": []}, {"a": []}).verdict is Verdict.CORRECT
    r = score_state({"a": {"x": 1}}, {"a": {}})
    assert r.verdict is Verdict.WRONG and r.points == 0


def test_root_empty_vs_nonempty():
    r = score_state({"a": 1}, {})
    assert r.verdict is Verdict.WRONG and r.points == 0


def test_registry_entry_ignores_output():
    out = ModelOutput("Antwort: egal", thinking="egal")
    ok = score("end_state", out, {"actual": EXP, "expected": EXP})
    assert ok.verdict is Verdict.CORRECT
    bad = score("end_state", out, {"actual": {"anzahl": 3}, "expected": {"anzahl": 2}})
    assert bad.verdict is Verdict.WRONG


@pytest.mark.parametrize(
    "spec",
    [{}, {"expected": {}}, {"actual": {}, "expected": []}, {"actual": {}, "expected": {}, "x": 1}],
)
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        score("end_state", ModelOutput(""), spec)
