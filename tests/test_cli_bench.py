import json

import pytest
import yaml
from typer.testing import CliRunner

from conftest import write_cfg, write_manifest
from llmbench import cli, paths
from llmbench.ollama.client import ShowInfo

runner = CliRunner()


class FakeInst:
    def __init__(self, port, log_path=None, **kw):
        self.port = port

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def env_snapshot(self):
        return {"OLLAMA_HOST": "127.0.0.1:1"}

    def backend(self):
        return {"inference_compute": [], "flash_attention_line": None}


class FakeClient:
    def __init__(self, base_url=None, **kw):
        pass

    def version(self):
        return "0.0"

    def show(self, name):
        return ShowInfo(family="f")

    def ps(self):
        return []

    def close(self):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = write_cfg(
        tmp_path / "config",
        models={"models": [{"name": "m:1"}]},
        suites={
            "suites": {
                "perf": {"version": "9", "preset": "greedy", "areas": [], "repeats": 2, "warmup": 1}
            }
        },
    )
    monkeypatch.setattr(paths, "CONFIG_DIR", cfg)
    monkeypatch.setattr(paths, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cli, "OllamaInstance", FakeInst)
    monkeypatch.setattr(cli, "OllamaClient", FakeClient)
    monkeypatch.setattr(cli.manifest, "git_info", lambda *a: None)
    return tmp_path


def fake_run(
    client, models, grid, repeats, warmup, preset, out_dir, rng_seed, on_result=None, **kw
):
    if kw.get("on_model_done"):
        kw["on_model_done"](
            models[0], {"size": 10, "size_vram": 10, "options_effective": {"num_ctx": 2048}}
        )
    rec = {
        "model": models[0],
        "phase": "measure",
        "cell": {"prompt_tokens": 128, "output_tokens": 128},
        "prefill_tps": 1.0,
        "decode_tps": 2.0,
        "ttft_wall_ns": 1e6,
        "prompt_eval_count": 1,
        "eval_count": 1,
        "output_short": False,
        "total_duration_ns": 1,
        "wall_total_ns": 2,
    }
    (out_dir / "perf.jsonl").write_text(json.dumps(rec) + "\n")
    return {"models": {models[0]: {"size": 10, "size_vram": 10}}}


def test_bench_ok(env, monkeypatch):
    seen = {}

    def run(*a, **k):
        seen["args"] = a
        return fake_run(*a, **k)

    monkeypatch.setattr(cli, "run_perf", run)
    out = env / "out"
    r = runner.invoke(cli.app, ["bench", "perf", "--grid", "smoke", "--out-dir", str(out)])
    assert r.exit_code == 0, r.output
    assert seen["args"][3:5] == (2, 1)  # repeats/warmup aus Suite
    led = [json.loads(x) for x in (out / "ledger.jsonl").read_text().splitlines()]
    assert led[0]["status"] == "ok" and led[0]["attempt"] == 1 and led[0]["kind"] == "perf"
    run_dir = next(p for p in out.iterdir() if p.is_dir())
    assert (run_dir / "summary.json").is_file()
    m = json.loads((run_dir / "manifest.json").read_text())
    assert m["models"][0]["offload"] is False and m["ollama"]["version"] == "0.0"
    assert m["suite_version"] == "9" and m["status"] == "ok"
    assert m["options_effective"] == {"m:1": {"num_ctx": 2048}}
    assert not list(run_dir.glob("*.tmp"))
    assert runner.invoke(cli.app, ["perf", "show", str(run_dir)]).exit_code == 0
    runner.invoke(
        cli.app, ["bench", "perf", "--out-dir", str(out), "--repeats", "1", "--models", "m:1"]
    )
    assert json.loads((out / "ledger.jsonl").read_text().splitlines()[1])["attempt"] == 2
    runner.invoke(cli.app, ["bench", "perf", "--out-dir", str(out), "--no-ledger"])
    assert len((out / "ledger.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize(
    ("exc", "status"), [(RuntimeError("x"), "failed"), (KeyboardInterrupt(), "aborted")]
)
def test_bench_failure_ledger(env, monkeypatch, exc, status):
    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(cli, "run_perf", boom)
    out = env / "out"
    r = runner.invoke(cli.app, ["bench", "perf", "--out-dir", str(out)])
    assert r.exit_code != 0
    assert json.loads((out / "ledger.jsonl").read_text())["status"] == status


def test_bench_bad_grid(env):
    r = runner.invoke(cli.app, ["bench", "perf", "--grid", "nix", "--out-dir", str(env / "o")])
    assert r.exit_code == 1


def test_perf_show_variants(tmp_path):
    assert runner.invoke(cli.app, ["perf", "show", str(tmp_path)]).exit_code == 1
    (tmp_path / "perf.jsonl").write_text(
        json.dumps(
            {
                "model": "m",
                "phase": "measure",
                "cell": {"prompt_tokens": 1, "output_tokens": 1},
                "output_short": False,
            }
        )
        + "\n"
    )
    assert runner.invoke(cli.app, ["perf", "show", str(tmp_path)]).exit_code == 0


def test_models_sync(env):
    md = env / "models"
    f = write_manifest(md, "m", "1")
    data = json.loads(f.read_text())
    blob = md / "blobs" / ("sha256-" + "b" * 64)
    blob.parent.mkdir(parents=True)
    blob.write_text(json.dumps({"file_type": "Q4_K_M"}))
    data["config"]["digest"] = "sha256:" + "b" * 64
    f.write_text(json.dumps(data))
    cfgf = paths.CONFIG_DIR / "models.yaml"
    cfgf.write_text(yaml.safe_dump({"models": [{"name": "m:1"}, {"name": "fehlt:1"}]}))
    r = runner.invoke(cli.app, ["models", "sync"])
    assert r.exit_code == 0, r.output
    got = yaml.safe_load(cfgf.read_text())["models"]
    assert got[0]["quant"] == "Q4_K_M" and got[0]["size_bytes"] == 310
    assert got[0]["digest"].startswith("sha256:") and got[1]["digest"] is None


def test_models_sync_bad_config(env):
    (paths.CONFIG_DIR / "models.yaml").write_text("models: 5\n")
    assert runner.invoke(cli.app, ["models", "sync"]).exit_code == 1


def test_bench_config_error_writes_ledger(env):
    (paths.CONFIG_DIR / "models.yaml").write_text("models: 5\n")
    out = env / "out"
    r = runner.invoke(cli.app, ["bench", "perf", "--out-dir", str(out)])
    assert r.exit_code == 1
    led = json.loads((out / "ledger.jsonl").read_text())
    assert led["status"] == "failed" and "models.yaml" in led["error"]


def test_bench_bad_grid_ledger(env):
    out = env / "o"
    runner.invoke(cli.app, ["bench", "perf", "--grid", "nix", "--out-dir", str(out)])
    assert json.loads((out / "ledger.jsonl").read_text())["status"] == "failed"


def test_bench_manifest_early_and_on_abort(env, monkeypatch):
    seen = {}

    def run(client, models, *a, on_model_done=None, **k):
        run_dir = next(p for p in (env / "out").iterdir() if p.is_dir())
        seen["early"] = json.loads((run_dir / "manifest.json").read_text())
        on_model_done(models[0], {"size": 1, "size_vram": 1, "options_effective": {"a": 1}})
        seen["mid"] = json.loads((run_dir / "manifest.json").read_text())
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_perf", run)
    r = runner.invoke(cli.app, ["bench", "perf", "--out-dir", str(env / "out")])
    assert r.exit_code != 0
    assert seen["early"]["status"] == "running" and seen["early"]["ollama"]["version"] == "0.0"
    assert "backend" in seen["early"]["ollama"] and seen["early"]["models"] == []
    assert len(seen["mid"]["models"]) == 1 and seen["mid"]["options_effective"] == {"m:1": {"a": 1}}
    run_dir = next(p for p in (env / "out").iterdir() if p.is_dir())
    final = json.loads((run_dir / "manifest.json").read_text())
    assert final["status"] == "aborted" and len(final["models"]) == 1


def test_perf_show_bare_run_id(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    (runs / "20260101-000000-abcd").mkdir(parents=True)
    (runs / "20260101-000000-abcd" / "summary.json").write_text('{"cells": []}')
    monkeypatch.setattr(paths, "RUNS_DIR", runs)
    monkeypatch.chdir(tmp_path)
    assert cli._resolve_run(cli.Path("20260101-000000-abcd")) == runs / "20260101-000000-abcd"
    assert cli._resolve_run(cli.Path("gibtsnicht")) == cli.Path("gibtsnicht")
