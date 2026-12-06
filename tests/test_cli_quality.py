import json

import pytest
from typer.testing import CliRunner

from conftest import write_cfg
from llmbench import cli, paths
from llmbench.ollama.client import ChatResult
from llmbench.tasks import registry
from llmbench.tasks.base import Item

runner = CliRunner()


def mk(i, area="extraction", ref_ok=True):
    return Item(
        id=f"{area}/t/{i}",
        area=area,
        subtype="t",
        prompt=f"Frage {i}",
        scorer="exact",
        spec={"targets": [str(i)]},
        reference=f"Antwort: {i}" if ref_ok else "Antwort: x",
    )


class FakeInst:
    def __init__(self, port, log_path=None, **kw):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def env_snapshot(self):
        return {}

    def backend(self):
        return {}


class FakeClient:
    crash = False

    def __init__(self, base_url=None, **kw):
        pass

    def version(self):
        return "0"

    def show(self, name):
        from llmbench.ollama.client import ShowInfo

        return ShowInfo(family="f")

    def ps(self):
        return []

    def close(self):
        pass

    def unload(self, m):
        pass

    def chat(self, model, messages, **kw):
        if FakeClient.crash and messages[-1]["content"] == "Frage 2":
            raise RuntimeError("Absturz")
        t = messages[-1]["content"]
        return ChatResult(content="Antwort: " + t.split()[-1], thinking="", done_reason="stop")


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = write_cfg(
        tmp_path / "config",
        models={"models": [{"name": "m:1"}]},
        suites={
            "suites": {
                "quick": {
                    "version": "1",
                    "preset": "greedy",
                    "areas": ["extraction"],
                    "repeats": 1,
                    "warmup": 0,
                    "items_per_area": 3,
                }
            }
        },
    )
    monkeypatch.setattr(paths, "CONFIG_DIR", cfg)
    monkeypatch.setattr(paths, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cli, "OllamaInstance", FakeInst)
    monkeypatch.setattr(cli, "OllamaClient", FakeClient)
    monkeypatch.setattr(cli.manifest, "git_info", lambda *a: None)
    FakeClient.crash = False
    state = {"items": [mk(1), mk(2), mk(3)]}
    monkeypatch.setattr(
        registry,
        "_generator",
        lambda a: (lambda seed, n: state["items"][:n]) if a == "extraction" else None,
    )
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    return tmp_path, state


def ledger_lines(base):
    p = base / "ledger.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []


def test_full_run(env):
    tmp, _ = env
    out = tmp / "runs"
    res = runner.invoke(cli.app, ["bench", "quality", "--out-dir", str(out)])
    assert res.exit_code == 0, res.output
    run = next(p for p in out.iterdir() if p.is_dir())
    man = json.loads((run / "manifest.json").read_text())
    assert man["kind"] == "quality" and man["status"] == "ok"
    assert man["grid"]["items_per_area"] == {"extraction": 3}
    assert len(man["grid"]["items_sha256"]) == 64
    assert man["options_effective"]["m:1"]["num_ctx"] == 1
    assert len((run / "items.jsonl").read_text().splitlines()) == 3
    assert (run / "summary.json").is_file()
    assert ledger_lines(out)[0]["status"] == "ok"
    show = runner.invoke(cli.app, ["quality", "show", str(run)])
    assert show.exit_code == 0 and "Wilson" in show.output


def test_ledger_on_failure_and_resume(env):
    tmp, _ = env
    out = tmp / "runs"
    FakeClient.crash = True
    res = runner.invoke(cli.app, ["bench", "quality", "--out-dir", str(out)])
    assert res.exit_code != 0
    led = ledger_lines(out)
    assert led[0]["status"] == "failed" and "Absturz" in led[0]["error"]
    run = next(p for p in out.iterdir() if p.is_dir())
    assert len((run / "results.jsonl").read_text().splitlines()) == 2  # warmup + Item 1
    FakeClient.crash = False
    res = runner.invoke(cli.app, ["bench", "quality", "--resume", str(run)])
    assert res.exit_code == 0, res.output
    lines = [json.loads(x) for x in (run / "results.jsonl").read_text().splitlines()]
    assert sorted(r["item_id"] for r in lines if r["phase"] == "item") == [
        "extraction/t/1",
        "extraction/t/2",
        "extraction/t/3",
    ]
    assert [x["status"] for x in ledger_lines(out)] == ["failed", "ok"]


def test_resume_hash_mismatch(env):
    tmp, state = env
    out = tmp / "runs"
    FakeClient.crash = True
    runner.invoke(cli.app, ["bench", "quality", "--out-dir", str(out)])
    run = next(p for p in out.iterdir() if p.is_dir())
    FakeClient.crash = False
    state["items"] = [mk(1), mk(2), mk(4)]
    res = runner.invoke(cli.app, ["bench", "quality", "--resume", str(run)])
    assert res.exit_code == 1
    assert "items.jsonl" in res.output
    assert ledger_lines(out)[-1]["status"] == "failed"


def test_no_ledger_and_unknown_suite(env):
    tmp, _ = env
    out = tmp / "runs"
    res = runner.invoke(
        cli.app, ["bench", "quality", "--suite", "gibts", "--no-ledger", "--out-dir", str(out)]
    )
    assert res.exit_code == 1
    assert ledger_lines(out) == []


def test_tasks_list_and_validate(env):
    res = runner.invoke(cli.app, ["tasks", "list", "--suite", "quick"])
    assert res.exit_code == 0 and "extraction" in res.output
    assert runner.invoke(cli.app, ["tasks", "validate", "--suite", "quick"]).exit_code == 0


def test_tasks_validate_fails(env):
    _, state = env
    state["items"] = [mk(1), mk(2, ref_ok=False), mk(3)]
    res = runner.invoke(cli.app, ["tasks", "validate", "--suite", "quick"])
    assert res.exit_code == 1
    assert "extraction/t/2" in res.output
