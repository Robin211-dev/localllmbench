import json
import re

from conftest import write_manifest
from llmbench import ledger, manifest
from llmbench.ollama.client import PsEntry, ShowInfo


def test_ledger_append_only(tmp_path):
    p = tmp_path / "sub" / "l.jsonl"
    assert ledger.count(p) == 0
    ledger.append({"run_id": "a", "x": "ä"}, p)
    first = p.read_text()
    ledger.append({"run_id": "b"}, p)
    assert p.read_text().startswith(first)
    assert ledger.count(p) == 2
    assert [json.loads(x)["run_id"] for x in p.read_text().splitlines()] == ["a", "b"]


def test_run_id():
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", manifest.new_run_id())


def test_build_manifest_fields(monkeypatch, tmp_path):
    monkeypatch.setattr(manifest, "git_info", lambda: {"commit": "abc", "dirty": True})
    # Rechnerdaten sind nicht versioniert: Test nutzt eine eigene hardware.yaml.
    hw = tmp_path / "hardware.yaml"
    hw.write_text('source: "test"\ngpu: "Testkarte RX 9070"\n', encoding="utf-8")
    real_load = manifest.load_hardware
    monkeypatch.setattr(manifest, "load_hardware", lambda path=None: real_load(hw))
    m = manifest.build_manifest(
        run_id="r",
        kind="perf",
        ledger_count=3,
        suite="perf",
        suite_version="0.1",
        seed=1,
        think=False,
        preset="greedy",
    )
    for k in (
        "run_id",
        "attempt",
        "kind",
        "started_utc",
        "llmbench_version",
        "python_version",
        "platform",
        "hardware",
        "git",
        "ollama",
        "models",
        "options",
        "preset",
        "grid",
        "seed",
        "think",
        "suite",
        "suite_version",
    ):
        assert k in m
    assert m["attempt"] == 4 and m["git"]["dirty"] is True
    assert set(m["platform"]) == {"platform", "machine", "cpu_count"}
    assert m["hardware"]["source"] == "test"
    assert "RX 9070" in m["hardware"]["gpu"]


def test_git_failure_none(monkeypatch, tmp_path):
    monkeypatch.setattr(manifest, "_git", lambda *a: None)
    assert manifest.git_info(tmp_path) is None


def test_git_real_failure_none(tmp_path):
    assert manifest._git(tmp_path / "gibtsnicht", "rev-parse", "HEAD") is None


def test_git_info_ok(monkeypatch, tmp_path):
    out = {"rev-parse": "deadbeef\n", "status": " M x\n"}
    monkeypatch.setattr(manifest, "_git", lambda root, *a: out[a[0]])
    assert manifest.git_info(tmp_path) == {"commit": "deadbeef", "dirty": True}


def test_hardware_missing(tmp_path):
    assert manifest.load_hardware(tmp_path / "nix.yaml") is None
    (tmp_path / "h.yaml").write_text("- a\n")
    assert manifest.load_hardware(tmp_path / "h.yaml") is None


class C:
    def show(self, name):
        return ShowInfo(family="llama", quantization_level="Q4_K_M")

    def ps(self):
        return [PsEntry(name="a:1", size=100, size_vram=60)]


def test_model_info(tmp_path):
    write_manifest(tmp_path, "a", "1")
    info = manifest.model_info(C(), "a:1", tmp_path)
    assert info["manifest_digest"].startswith("sha256:")
    assert info["offload"] is True and info["size_vram"] == 60
    assert info["show"]["family"] == "llama"
    info2 = manifest.model_info(C(), "b:1", tmp_path, size=10, size_vram=10)
    assert info2["manifest_digest"] is None and info2["offload"] is False
    assert manifest.model_info(C(), "zz", tmp_path)["offload"] is None
