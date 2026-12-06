import json
from pathlib import Path

import pytest

from llmbench.analysis.stats import (
    ItemResult,
    analyze,
    bootstrap_mean_ci,
    bradley_terry,
    collect,
    common_keys,
    comparable_areas,
    holm,
    mcnemar_exact,
    paired_compare,
)
from llmbench.runner.summary import wilson

RUN = Path(__file__).resolve().parents[2] / "runs" / "20261206-175346-c979" / "results.jsonl"


def rec(model, item, verdict, area="a", h="h", points=None, **kw):
    pts = points if points is not None else (1.0 if verdict == "correct" else 0.0)
    return {
        "model": model,
        "phase": "item",
        "item_id": item,
        "area": area,
        "content_hash": h,
        "verdict": verdict,
        "points": pts,
        **kw,
    }


def test_wilson_edges():
    assert wilson(0, 0) is None
    lo, hi = wilson(10, 10)  # type: ignore[misc]
    assert hi == pytest.approx(1.0) and 0.6 < lo < 1.0
    lo, hi = wilson(0, 10)  # type: ignore[misc]
    assert lo == pytest.approx(0.0) and 0.0 < hi < 0.4


def test_bootstrap_edges():
    assert bootstrap_mean_ci([]) is None
    assert bootstrap_mean_ci([0.5]) == (0.5, 0.5, 0.5)
    r = bootstrap_mean_ci([0.0, 1.0] * 20)
    assert r is not None
    m, lo, hi = r
    assert m == 0.5 and lo < 0.5 < hi
    assert r == bootstrap_mean_ci([0.0, 1.0] * 20)
    assert bootstrap_mean_ci([1.0] * 5) == (1.0, 1.0, 1.0)


def test_mcnemar():
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(1, 9) == pytest.approx(0.021484375)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(0, 0) == 1.0


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([]) == []
    assert holm([0.4, 0.3]) == pytest.approx([0.6, 0.6])


def test_collect_last_wins_and_hash():
    rs = [
        rec("m", "i1", "wrong"),
        rec("m", "i1", "correct"),
        rec("m", "i1", "wrong", h="other"),
        {"model": "m", "phase": "warmup"},
    ]
    res = collect(rs)
    assert len(res["m"]) == 2
    assert res["m"][("i1", "h")].correct
    assert not res["m"][("i1", "other")].correct


def test_legacy_unsupported():
    r = collect([rec("m", "i", "error", detail="HTTP 400: x does not support tools")])
    assert r["m"][("i", "h")].verdict == "unsupported"


def test_comparable_areas_and_keys():
    rs = []
    for i in range(3):
        rs.append(rec("x", f"g{i}", "correct", area="gen"))
        rs.append(rec("y", f"g{i}", "wrong", area="gen"))
        rs.append(rec("x", f"t{i}", "correct", area="tool"))
        rs.append(rec("y", f"t{i}", "unsupported", area="tool"))
        rs.append(rec("x", f"e{i}", "correct", area="only_x"))
    res = collect(rs)
    assert comparable_areas(res, ["x", "y"]) == ["gen"]
    assert comparable_areas(res, ["x"]) == ["gen", "only_x", "tool"]
    assert common_keys(res, ["x", "y"], ["gen"]) == [(f"g{i}", "h") for i in range(3)]


def _mk(patterns):
    rs = []
    for i, pat in enumerate(patterns):
        for m, ok in pat.items():
            rs.append(rec(m, f"i{i}", "correct" if ok else "wrong"))
    res = collect(rs)
    return res, sorted(res["A"])


def test_bt_dominant_and_identical():
    pats = [{"A": True, "B": False, "C": False}] * 30 + [{"A": True, "B": True, "C": False}] * 10
    res, keys = _mk(pats)
    r = bradley_terry(res, ["A", "B", "C"], keys, b_boot=200)
    assert r[0].model == "A"
    assert [e.model for e in r][-1] == "C"
    pats = [{"A": True, "B": True}, {"A": False, "B": False}, {"A": True, "B": False}] * 0
    pats = [{"A": True, "B": True}] * 5 + [{"A": False, "B": False}] * 5
    res, keys = _mk(pats)
    r = bradley_terry(res, ["A", "B"], keys, b_boot=100)
    assert abs(r[0].strength - r[1].strength) < 1e-6
    assert r[0].group == r[1].group == 1


def test_bt_small():
    res, keys = _mk([{"A": True}])
    assert len(bradley_terry(res, ["A"], keys)) == 1
    assert bradley_terry(res, [], keys) == []


def test_paired_symmetry():
    pats = (
        [{"A": True, "B": False}] * 8 + [{"A": False, "B": True}] * 2 + [{"A": True, "B": True}] * 5
    )
    res, keys = _mk(pats)
    ab = paired_compare(res, "A", "B", keys, b_boot=300)
    ba = paired_compare(res, "B", "A", keys, b_boot=300)
    assert ab.p == ba.p and ab.b01 == ba.b10 == 8 and ab.b10 == ba.b01 == 2
    assert ab.diff_points == pytest.approx(-ba.diff_points)
    assert ab.diff_lo == pytest.approx(-ba.diff_hi)
    assert ab.diff_hi == pytest.approx(-ba.diff_lo)
    assert ab.n == 15


def test_item_result_property():
    assert ItemResult("m", "i", "h", "a", "correct", 1.0).correct


def test_analyze_real_run():
    if not RUN.exists():
        pytest.skip("Lauf nicht vorhanden")
    records = [json.loads(line) for line in RUN.read_text().splitlines() if line.strip()]
    out = analyze(records)
    assert "agentic" not in out["comparable_areas"]
    assert "tool_calling" not in out["comparable_areas"]
    assert out["comparable_areas"]
    assert out["common"]["n_items"] > 0
    assert any("gemma3:4b" in n and "tool_calling" in n for n in out["notes"])
    assert len(out["pairs"]) == 3
    json.dumps(out)
