import json
import subprocess

import httpx

from conftest import write_cfg, write_manifest
from llmbench import doctor


def test_python():
    assert doctor.check_python((3, 13)).status == "ok"
    assert doctor.check_python((3, 12)).status == "fail"
    assert doctor.check_python().status in {"ok", "fail"}


def _fake_bin(tmp_path, out):
    b = tmp_path / "ollama"
    b.write_text(f"#!/bin/sh\necho '{out}'\n")
    b.chmod(0o755)
    return b


def test_binary(tmp_path):
    assert doctor.check_binary(tmp_path / "none", 1).status == "fail"
    ok = doctor.check_binary(_fake_bin(tmp_path, "client version is 0.9.9"), 1)
    assert (ok.status, ok.detail) == ("ok", "Version 0.9.9")
    assert doctor.check_binary(_fake_bin(tmp_path, "huh"), 1).status == "warn"


def test_binary_timeout(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise subprocess.TimeoutExpired("x", 10)

    monkeypatch.setattr(subprocess, "run", boom)
    assert doctor.check_binary(_fake_bin(tmp_path, "x"), 1).status == "fail"


def test_instance_ok():
    t = httpx.MockTransport(lambda r: httpx.Response(200, json={"version": "1.2.3"}))
    c = doctor.check_instance(11500, t)
    assert c.status == "ok" and "1.2.3" in c.detail


def test_instance_down():
    def h(r):
        raise httpx.ConnectError("nope")

    c = doctor.check_instance(11500, httpx.MockTransport(h))
    assert c.status == "warn" and "make serve" in c.detail
    t = httpx.MockTransport(lambda r: httpx.Response(500))
    assert doctor.check_instance(11500, t).status == "warn"


def test_budget(tmp_path):
    (tmp_path / "blobs").mkdir()
    f = tmp_path / "blobs" / "b"
    f.write_bytes(b"x" * 50)
    assert doctor.check_budget(tmp_path, 100).status == "ok"
    f.write_bytes(b"x" * 95)
    assert doctor.check_budget(tmp_path, 100).status == "warn"
    f.write_bytes(b"x" * 101)
    assert doctor.check_budget(tmp_path, 100).status == "fail"


def test_disk(tmp_path):
    assert doctor.check_disk(tmp_path, 1).status == "ok"
    assert doctor.check_disk(tmp_path, 10**18).status == "warn"


def test_config(tmp_path, cfg_dir):
    assert doctor.check_config(cfg_dir).status == "ok"
    (cfg_dir / "models.yaml").write_text(json.dumps({"models": [], "x": 1}))
    assert doctor.check_config(cfg_dir).status == "fail"
    assert doctor.check_models_vs_manifests(cfg_dir, tmp_path).status == "fail"


def test_models_vs_manifests(tmp_path):
    cfg = write_cfg(tmp_path / "c")
    md = tmp_path / "m"
    assert "ohne Manifest" in doctor.check_models_vs_manifests(cfg, md).detail
    write_manifest(md, "m", "1")
    assert doctor.check_models_vs_manifests(cfg, md).status == "ok"
    write_manifest(md, "extra", "2")
    c = doctor.check_models_vs_manifests(cfg, md)
    assert c.status == "warn" and "nicht in models.yaml" in c.detail


def test_run_checks(tmp_path, cfg_dir):
    t = httpx.MockTransport(lambda r: httpx.Response(200, json={"version": "1"}))
    res = doctor.run_checks(
        config_dir=cfg_dir,
        models_dir=tmp_path,
        binary=tmp_path / "x",
        port=1,
        transport=t,
        project_dir=tmp_path,
    )
    assert len(res) == 7


def test_binary_env_keeps_ollama_inside_project(tmp_path, monkeypatch):
    # Regression: echtes ollama bricht ohne HOME ab („Version nicht erkennbar“).
    fake = tmp_path / "ollama"
    fake.write_text("")
    seen: dict[str, str] = {}

    def fake_run(cmd, **kw):
        seen.update(kw["env"])
        return subprocess.CompletedProcess(cmd, 0, "", "Warning: client version is 9.9.9")

    monkeypatch.setattr(doctor.subprocess, "run", fake_run)
    c = doctor.check_binary(fake, 11500)
    assert c.status == "ok" and "9.9.9" in c.detail
    root = str(doctor.paths.ROOT)
    assert seen["HOME"].startswith(root)
    assert seen["OLLAMA_MODELS"].startswith(root)
    assert seen["OLLAMA_HOST"] == "127.0.0.1:11500"
