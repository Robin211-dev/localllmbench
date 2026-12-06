"""Isolierte Ollama-Instanz als Context-Manager (Env wie scripts/ollama-serve.sh)."""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from types import TracebackType
from typing import IO, Any

import httpx

from llmbench import paths, settings


class InstanceError(Exception):
    """Instanz konnte nicht gestartet werden."""


_KV = re.compile(r"(\w[\w.\-]*)=(\"[^\"]*\"|\S+)")


def parse_backend(log_text: str) -> dict[str, Any]:
    """Extrahiert 'inference compute'-Zeilen (key=value) und die erste Flash-Attention-Zeile."""
    compute: list[dict[str, str]] = []
    flash: str | None = None
    for line in log_text.splitlines():
        low = line.lower()
        if "inference compute" in low:
            compute.append({k: v.strip('"') for k, v in _KV.findall(line)})
        if flash is None and ("flash_attn" in low or "flash attention" in low):
            flash = line.strip()
    return {"inference_compute": compute, "flash_attention_line": flash}


class OllamaInstance:
    def __init__(
        self,
        port: int,
        models_dir: Path | None = None,
        binary: Path | None = None,
        log_path: Path | None = None,
        extra_env: dict[str, str] | None = None,
        reuse: bool = False,
        start_timeout: float = 60.0,
    ) -> None:
        self.port = port
        self.models_dir = models_dir if models_dir is not None else paths.MODELS_DIR
        self.binary = binary if binary is not None else paths.VENDOR_OLLAMA
        self.log_path = log_path if log_path is not None else paths.ROOT / ".cache" / "ollama.log"
        self.extra_env = dict(extra_env or {})
        self.reuse = reuse
        self.start_timeout = start_timeout
        self.base_url = settings.base_url(port=port)
        self._proc: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None

    def _env(self) -> dict[str, str]:
        env = {
            "HOME": str(paths.ROOT / ".cache" / "ollama-home"),
            "OLLAMA_HOST": f"{settings.OLLAMA_HOST}:{self.port}",
            "OLLAMA_MODELS": str(self.models_dir),
            "OLLAMA_MAX_LOADED_MODELS": "1",
            "OLLAMA_NUM_PARALLEL": "1",
            "OLLAMA_KEEP_ALIVE": "2m",
            "OLLAMA_NOPRUNE": "1",
            "PATH": os.environ.get("PATH", ""),
        }
        env.update(self.extra_env)
        return env

    def env_snapshot(self) -> dict[str, str]:
        return {k: v for k, v in sorted(self._env().items()) if k.startswith("OLLAMA_")}

    def _alive(self) -> bool:
        try:
            with httpx.Client(timeout=2, trust_env=False) as c:
                return c.get(f"{self.base_url}/api/version").status_code == 200
        except httpx.HTTPError:
            return False

    def log_text(self) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def backend(self) -> dict[str, Any]:
        return parse_backend(self.log_text())

    def start(self) -> None:
        if self._alive():
            if self.reuse:
                return
            raise InstanceError(f"Instanz läuft bereits auf Port {self.port}")
        if not self.binary.is_file():
            raise InstanceError(f"Ollama-Binary fehlt: {self.binary}")
        try:
            self._launch_and_wait()
        except BaseException:
            self.stop()
            raise

    def _launch_and_wait(self) -> None:
        env = self._env()
        Path(env["HOME"]).mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("ab")
        self._proc = subprocess.Popen(
            [str(self.binary), "serve"],
            env=env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + self.start_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                break
            if self._alive():
                return
            time.sleep(0.25)
        tail = "\n".join(self.log_text().splitlines()[-15:])
        raise InstanceError(f"Ollama startete nicht innerhalb {self.start_timeout:.0f} s:\n{tail}")

    def _signal_group(self, proc: subprocess.Popen[bytes], sig: int) -> None:
        # start_new_session=True: Prozessgruppe == pid des Servers (inkl. Runner-Kinder)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            self._signal_group(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._signal_group(proc, signal.SIGKILL)
                proc.wait()
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self) -> OllamaInstance:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
