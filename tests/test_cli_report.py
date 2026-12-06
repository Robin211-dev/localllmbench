import json
import sys
import types

import pytest
from typer.testing import CliRunner

from llmbench import cli, paths

runner = CliRunner()


def mkrun(base, name, kind):
    d = base / name
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"run_id": name, "kind": kind, "models": []}))
    if kind == "quality":
        (d / "results.jsonl").write_text(json.dumps({"model": "m", "verdict": "correct"}) + "\n")
    else:
        row = {"model": "m", "prompt_tokens": 1, "output_tokens": 1, "n": 2}
        (d / "summary.json").write_text(json.dumps({"rows": [row]}))
    return d


@pytest.fixture
def fakes(monkeypatch):
    calls = {"analyze": [], "rescore": []}
    pkg = types.ModuleType("llmbench.analysis")
    pkg.__path__ = []  # type: ignore[attr-defined]
    st = types.ModuleType("llmbench.analysis.stats")
    rs = types.ModuleType("llmbench.analysis.rescore")

    def analyze(records):
        calls["analyze"].append(records)
        return {
            "models": ["m"],
            "areas": {},
            "pairs": [],
            "notes": [],
            "common": {},
            "ranking": [{"model": "m", "strength": 1.0, "lo": 0.5, "hi": 1.5, "group": 1}],
        }

    def rescore_run(d):
        calls["rescore"].append(d)
        info = types.SimpleNamespace(changed=1, transitions={"a->b": 1})
        return [{"model": "m", "verdict": "wrong"}], info

    st.analyze = analyze  # type: ignore[attr-defined]
    rs.rescore_run = rescore_run  # type: ignore[attr-defined]
    pkg.stats = st  # type: ignore[attr-defined]
    pkg.rescore = rs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llmbench.analysis", pkg)
    monkeypatch.setitem(sys.modules, "llmbench.analysis.stats", st)
    monkeypatch.setitem(sys.modules, "llmbench.analysis.rescore", rs)
    return calls


def test_report_rescore(tmp_path, monkeypatch, fakes):
    runs = tmp_path / "runs"
    mkrun(runs, "q1", "quality")
    mkrun(runs, "q2", "quality")
    mkrun(runs, "p1", "perf")
    monkeypatch.setattr(paths, "RUNS_DIR", runs)
    out = tmp_path / "out" / "b.html"
    res = runner.invoke(cli.app, ["report", "q1", "q2", str(runs / "p1"), "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert out.is_file() and "Geschwindigkeit" in out.read_text()
    assert len(fakes["rescore"]) == 2 and len(fakes["analyze"][0]) == 2
    assert "Gruppe 1: m" in res.output
    assert "geänderte Urteile: 2" in out.read_text()


def test_report_no_rescore(tmp_path, monkeypatch, fakes):
    runs = tmp_path / "runs"
    mkrun(runs, "q1", "quality")
    monkeypatch.setattr(paths, "RUNS_DIR", runs)
    out = tmp_path / "b.html"
    res = runner.invoke(cli.app, ["report", "q1", "--no-rescore", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert not fakes["rescore"]
    assert fakes["analyze"][0][0]["verdict"] == "correct"


def test_report_invalid_id(tmp_path, monkeypatch, fakes):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    res = runner.invoke(cli.app, ["report", "nope", "--out", str(tmp_path / "x.html")])
    assert res.exit_code == 1


def test_report_refuses_runs_dir(tmp_path, monkeypatch, fakes):
    runs = tmp_path / "runs"
    mkrun(runs, "p1", "perf")
    monkeypatch.setattr(paths, "RUNS_DIR", runs)
    res = runner.invoke(cli.app, ["report", "p1", "--out", str(runs / "b.html")])
    assert res.exit_code == 1
    assert not (runs / "b.html").exists()
