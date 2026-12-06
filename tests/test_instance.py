import signal
import subprocess

import httpx
import pytest

from llmbench.ollama import instance as inst_mod
from llmbench.ollama.instance import InstanceError, OllamaInstance, parse_backend

LOG = """\
time=2026 level=INFO source=routes.go msg="server config"
time=2026 level=INFO source=types.go msg="inference compute" id=0 library=Vulkan name=Vulkan0 \
description="AMD Radeon RX 9070 XT" total="16.0 GiB" available="10.3 GiB"
time=2026 level=INFO msg="inference compute" library=cpu total="31 GiB"
time=2026 level=INFO msg="flash attention enabled"
time=2026 level=INFO msg="flash_attn = 1"
"""


def test_parse_backend():
    b = parse_backend(LOG)
    assert len(b["inference_compute"]) == 2
    first = b["inference_compute"][0]
    assert first["library"] == "Vulkan" and first["description"] == "AMD Radeon RX 9070 XT"
    assert first["available"] == "10.3 GiB"
    assert b["flash_attention_line"] == 'time=2026 level=INFO msg="flash attention enabled"'
    assert parse_backend("nichts") == {"inference_compute": [], "flash_attention_line": None}


def test_env_snapshot(tmp_path):
    i = OllamaInstance(11999, models_dir=tmp_path, extra_env={"OLLAMA_DEBUG": "1"})
    e = i.env_snapshot()
    assert e["OLLAMA_HOST"] == "127.0.0.1:11999"
    assert e["OLLAMA_MAX_LOADED_MODELS"] == "1" and e["OLLAMA_NUM_PARALLEL"] == "1"
    assert e["OLLAMA_NOPRUNE"] == "1" and e["OLLAMA_KEEP_ALIVE"] == "2m"
    assert e["OLLAMA_DEBUG"] == "1" and e["OLLAMA_MODELS"] == str(tmp_path)
    assert "HOME" not in e


class FakeProc:
    def __init__(self, hang=False, exit_early=False):
        self.hang, self.exit_early = hang, exit_early
        self.terminated = self.killed = False
        self.pid = 4242

    def poll(self):
        return 1 if self.exit_early or self.killed else (0 if self.terminated else None)

    def wait(self, timeout=None):
        if self.hang and not self.killed:
            raise subprocess.TimeoutExpired("x", timeout)


@pytest.fixture(autouse=True)
def fake_killpg(monkeypatch):
    class Sent(list):
        procs: list = []

    sent = Sent()
    procs = sent.procs = []

    def killpg(pgid, sig):
        sent.append((pgid, sig))
        for p in procs:
            if sig == signal.SIGTERM:
                p.terminated = True
            else:
                p.killed = True

    monkeypatch.setattr(inst_mod.os, "killpg", killpg)
    return sent


def make(tmp_path, **kw):
    b = tmp_path / "ollama"
    b.write_text("")
    return OllamaInstance(11999, models_dir=tmp_path, binary=b, log_path=tmp_path / "o.log", **kw)


def test_start_stop(tmp_path, monkeypatch, fake_killpg):
    calls = {}
    proc = FakeProc()
    fake_killpg.procs.append(proc)

    def popen(cmd, **kw):
        calls["cmd"], calls["env"], calls["kw"] = cmd, kw["env"], kw
        return proc

    monkeypatch.setattr(inst_mod.subprocess, "Popen", popen)
    alive = iter([False, False, True])
    i = make(tmp_path)
    monkeypatch.setattr(i, "_alive", lambda: next(alive))
    monkeypatch.setattr(inst_mod.time, "sleep", lambda s: None)
    with i:
        assert calls["cmd"][1] == "serve"
        assert calls["env"]["OLLAMA_HOST"] == "127.0.0.1:11999"
    assert calls["kw"]["start_new_session"] is True
    assert proc.terminated
    assert fake_killpg == [(4242, signal.SIGTERM)]


def test_already_running(tmp_path, monkeypatch):
    i = make(tmp_path)
    monkeypatch.setattr(i, "_alive", lambda: True)
    with pytest.raises(InstanceError, match="läuft bereits"):
        i.start()
    j = make(tmp_path, reuse=True)
    monkeypatch.setattr(j, "_alive", lambda: True)
    j.start()


def test_missing_binary(tmp_path, monkeypatch):
    i = OllamaInstance(11999, binary=tmp_path / "nix", log_path=tmp_path / "l")
    monkeypatch.setattr(i, "_alive", lambda: False)
    with pytest.raises(InstanceError, match="Binary"):
        i.start()


def test_start_failure_shows_log(tmp_path, monkeypatch):
    (tmp_path / "o.log").write_text("zeile1\nFEHLER xyz\n")
    monkeypatch.setattr(inst_mod.subprocess, "Popen", lambda cmd, **kw: FakeProc(exit_early=True))
    i = make(tmp_path)
    monkeypatch.setattr(i, "_alive", lambda: False)
    with pytest.raises(InstanceError, match="FEHLER xyz"):
        i.start()
    assert i.backend()["inference_compute"] == []


def test_kill_on_hang(tmp_path, fake_killpg):
    proc = FakeProc(hang=True)
    fake_killpg.procs.append(proc)
    i = make(tmp_path)
    i._proc = proc
    i.stop()
    assert proc.terminated and proc.killed
    assert fake_killpg == [(4242, signal.SIGTERM), (4242, signal.SIGKILL)]


def test_stop_ignores_vanished_group(tmp_path, monkeypatch):
    def gone(pgid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(inst_mod.os, "killpg", gone)
    i = make(tmp_path)
    i._proc = FakeProc()
    i.stop()


def test_start_interrupt_stops_process(tmp_path, monkeypatch, fake_killpg):
    proc = FakeProc()
    fake_killpg.procs.append(proc)
    monkeypatch.setattr(inst_mod.subprocess, "Popen", lambda cmd, **kw: proc)
    i = make(tmp_path)

    def alive():
        if i._proc is None:
            return False
        raise KeyboardInterrupt

    monkeypatch.setattr(i, "_alive", alive)
    with pytest.raises(KeyboardInterrupt):
        i.start()
    assert proc.terminated and i._proc is None and i._log is None


def test_alive_ignores_proxy_env(monkeypatch):
    seen = {}
    real = httpx.Client

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setattr(inst_mod.httpx, "Client", spy)
    i = OllamaInstance(1)
    i.base_url = "http://127.0.0.1:1"
    assert i._alive() is False
    assert seen["trust_env"] is False


def test_alive_false_on_connect_error(tmp_path):
    i = make(tmp_path)
    i.base_url = "http://127.0.0.1:1"
    assert i._alive() is False
    assert i.log_text() == ""
