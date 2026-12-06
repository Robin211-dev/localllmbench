"""Tests mit Fake-Binary. Parserformate: Format unverified gegen echte Version."""

import json
import stat
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import write_manifest
from llmbench import cli, paths
from llmbench.expert import llamacpp

BENCH = json.dumps(
    [
        {
            "model_filename": "m.gguf",
            "n_prompt": 512,
            "n_gen": 0,
            "avg_ts": 1500.5,
            "stddev_ts": 3.2,
            "samples_ts": [1498.0, 1503.0],
        },
        {
            "model_filename": "m.gguf",
            "n_prompt": 0,
            "n_gen": 128,
            "avg_ts": 90.1,
            "stddev_ts": 0.4,
            "samples_ts": [90.0, 90.2],
        },
    ]
)
KLD = """load_tensors: foo
====== Perplexity statistics ======
Mean PPL(Q)                   :  10.123456 +/-   0.100000
Mean PPL(base)                :  10.000000 +/-   0.100000
====== KL divergence statistics ======
Mean    KLD:   0.012345 +/-   0.000123
Maximum KLD:   3.000000
99.0%   KLD:   0.150000
Median  KLD:   0.003000
====== Token probability statistics ======
Same top p: 95.123 +/- 0.050 %
"""


def fake(tmp_path: Path, stdout: str, rc: int = 0) -> Path:
    p = tmp_path / "fake"
    p.write_text(f"#!{sys.executable}\nimport sys\nprint({stdout!r})\nsys.exit({rc})\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


def test_parse_bench() -> None:
    r = llamacpp.parse_bench_json("log line\n" + BENCH)
    assert [x["test"] for x in r] == ["pp", "tg"]
    assert r[0]["mean_ts"] == 1500.5 and r[1]["std_ts"] == 0.4
    with pytest.raises(ValueError):
        llamacpp.parse_bench_json("nix")


def test_parse_kld() -> None:
    r = llamacpp.parse_kld_output(KLD)
    assert r == {
        "mean_kld": 0.012345,
        "median_kld": 0.003,
        "p99_kld": 0.15,
        "same_top_p": 95.123,
        "ppl": 10.123456,
    }
    assert set(llamacpp.parse_kld_output("leer").values()) == {None}


def test_argv() -> None:
    a = llamacpp.build_bench_argv(Path("b"), Path("g"), n_prompt=1, n_gen=2, repetitions=3)
    assert a[-2:] == ["-o", "json"] and "-ngl" in a and a[a.index("-r") + 1] == "3"
    k = llamacpp.build_kld_argv(
        Path("b"), Path("g"), base_logits=Path("L"), text_file=Path("t"), ctx=256
    )
    assert "--kl-divergence" in k and k[k.index("--kl-divergence-base") + 1] == "L"


def test_gguf_path(tmp_path: Path) -> None:
    f = write_manifest(tmp_path, "m", "1")
    f.write_text(
        json.dumps(
            {
                "layers": [
                    {"mediaType": "application/vnd.ollama.image.params", "digest": "sha256:p"},
                    {"mediaType": llamacpp.MODEL_MEDIA_TYPE, "digest": "sha256:abc"},
                ]
            }
        )
    )
    assert llamacpp.gguf_path("m:1", tmp_path) == tmp_path / "blobs" / "sha256-abc"
    write_manifest(tmp_path, "n", "1")
    with pytest.raises(ValueError):
        llamacpp.gguf_path("n:1", tmp_path)
    with pytest.raises(FileNotFoundError):
        llamacpp.gguf_path("x:1", tmp_path)


def test_find_binary_no_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    assert llamacpp.find_binary("sh") is None
    assert llamacpp.find_binary("../x") is None


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(paths, "LEDGER", tmp_path / "runs" / "ledger.jsonl")
    monkeypatch.setattr(paths, "MODELS_DIR", tmp_path / "models")
    f = write_manifest(tmp_path / "models", "m", "1")
    f.write_text(
        json.dumps({"layers": [{"mediaType": llamacpp.MODEL_MEDIA_TYPE, "digest": "sha256:abc"}]})
    )
    return tmp_path


def test_missing_binary_exit2(env: Path) -> None:
    r = CliRunner().invoke(cli.app, ["expert", "bench", "m:1"])
    assert r.exit_code == 2
    assert "vendor/llama.cpp" in r.output and "Download" in r.output
    assert not (env / "runs").exists()


def test_bench_run(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fb = fake(env, BENCH)
    monkeypatch.setattr(llamacpp, "find_binary", lambda n: fb)
    r = CliRunner().invoke(cli.app, ["expert", "bench", "m:1", "--repetitions", "2"])
    assert r.exit_code == 0, r.output
    line = json.loads((env / "runs" / "ledger.jsonl").read_text().splitlines()[0])
    assert line["kind"] == "expert-bench" and line["status"] == "done"
    d = Path(line["dir"])
    assert json.loads((d / "manifest.json").read_text())["status"] == "done"
    assert json.loads((d / "result.json").read_text())["result"][0]["test"] == "pp"


def test_kld_run_and_failure(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fb = fake(env, KLD)
    monkeypatch.setattr(llamacpp, "find_binary", lambda n: fb)
    args = ["expert", "kld", "m:1", "--base-logits", "L", "--text", "t"]
    assert CliRunner().invoke(cli.app, args).exit_code == 0
    bad = fake(env, "boom", rc=3)
    monkeypatch.setattr(llamacpp, "find_binary", lambda n: bad)
    assert CliRunner().invoke(cli.app, args).exit_code == 1
    lines = (env / "runs" / "ledger.jsonl").read_text().splitlines()
    assert [json.loads(x)["status"] for x in lines] == ["done", "failed"]


def test_status(env: Path) -> None:
    r = CliRunner().invoke(cli.app, ["expert", "status"])
    assert r.exit_code == 0 and "fehlt" in r.output and "Budget" in r.output
    assert "sha256-abc" in r.output.replace("\n", "")
