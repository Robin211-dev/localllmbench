"""Ausführung von Modell-Code in bubblewrap (kein Netz, kein Home, kein Projekt).

Namensraum innerhalb der Sandbox:
- `/usr` read-only, `/bin /lib /lib64 /sbin` als Symlinks nach `usr/...`
- `/proc`, `/dev`, `/tmp` (tmpfs, 64 MiB) neu; Wurzel per `--remount-ro /` schreibgeschützt
- das Python-Installationsverzeichnis read-only unter demselben Pfad wie auf dem Host
  (die Elternverzeichnisse darüber sind leer; Projekt, Home und /etc sind NICHT sichtbar;
  /etc wird nicht gebraucht, `python -I` läuft ohne)
- nur der Arbeitsordner (`ROOT/.cache/sandbox/<uuid>`) ist beschreibbar, als `/work`
- `--unshare-all` (Netz, PID, IPC, UTS, User, Cgroup), `--die-with-parent`, `--new-session`
- leere Umgebung; Limits per `prlimit` (Adressraum, CPU, Prozesse, Dateigröße, Dateien)
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from ..paths import ROOT

SANDBOX_DIR = ROOT / ".cache" / "sandbox"
_PYTHON_REL = Path(".cache/uv-python/cpython-3.13-linux-x86_64-gnu/bin/python3.13")
_TRUNC_MARK = "\n...[gekürzt]...\n"
_FLOOD_FACTOR = 64  # so viel Rohausgabe (Vielfaches von max_output) -> Abbruch


@dataclass(frozen=True)
class SandboxResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    killed_reason: str | None = None


def host_python() -> Path:
    """Aufgelöster Interpreter des projektlokalen Python (ohne Symlinks)."""
    return (ROOT / _PYTHON_REL).resolve()


def python_install_dir() -> Path:
    return host_python().parent.parent


def python_cmd() -> list[str]:
    """Interpreter im Sandbox-Namensraum (gleicher Pfad wie auf dem Host), isoliert (-I)."""
    return [str(host_python()), "-I"]


def build_bwrap_argv(workdir: Path, argv: list[str], *, timeout_s: float, mem_mb: int) -> list[str]:
    cmd = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for link in ("bin", "lib", "lib64", "sbin"):
        if os.path.lexists(f"/{link}"):
            cmd += ["--symlink", f"usr/{'bin' if link == 'sbin' else link}", f"/{link}"]
    inst = str(python_install_dir())
    cmd += [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        "67108864",  # /tmp-tmpfs auf 64 MiB begrenzt (tmpfs zählt nicht in RLIMIT_AS)
        "--tmpfs",
        "/tmp",  # noqa: S108 - Pfad INNERHALB der Sandbox
        "--ro-bind",
        inst,
        inst,
        "--bind",
        str(workdir),
        "/work",
        "--remount-ro",
        "/",  # Wurzel-tmpfs schreibgeschützt; nur /work und /tmp sind beschreibbar
        "--chdir",
        "/work",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin",
        "--setenv",
        "HOME",
        "/work",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "PYTHONHASHSEED",
        "0",
        "prlimit",
        f"--as={int(mem_mb) * 1024 * 1024}",
        f"--cpu={math.ceil(timeout_s) + 1}",
        "--nproc=64",
        "--fsize=10485760",
        "--nofile=64",
        "--",
        *argv,
    ]
    return cmd


class _Capture(threading.Thread):
    """Liest eine Pipe; behält Kopf und Ende, zählt alles (begrenzter Speicher)."""

    def __init__(self, stream, keep: int) -> None:  # type: ignore[no-untyped-def]
        super().__init__(daemon=True)
        self.stream = stream
        self.half = max(keep // 2, 1)
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0

    def run(self) -> None:
        while chunk := self.stream.read1(65536):
            self.total += len(chunk)
            room = self.half - len(self.head)
            if room > 0:
                self.head += chunk[:room]
                chunk = chunk[room:]
            if chunk:
                self.tail += chunk
                if len(self.tail) > self.half:
                    del self.tail[: len(self.tail) - self.half]

    def text(self) -> str:
        if self.total <= 2 * self.half:
            data = bytes(self.head + self.tail)
            return data.decode("utf-8", errors="replace")
        head = bytes(self.head).decode("utf-8", errors="replace")
        tail = bytes(self.tail).decode("utf-8", errors="replace")
        return head + _TRUNC_MARK + tail


def _safe_name(name: str) -> Path:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError(f"Unzulässiger Dateiname: {name!r}")
    return p


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)


def run_in_sandbox(
    files: dict[str, str],
    argv: list[str],
    *,
    timeout_s: float = 10,
    mem_mb: int = 512,
    max_output: int = 65536,
    stdin_data: str | None = None,
) -> SandboxResult:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    workdir = SANDBOX_DIR / uuid.uuid4().hex
    workdir.mkdir(mode=0o700)
    try:
        for name, content in files.items():
            target = workdir / _safe_name(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        cmd = build_bwrap_argv(workdir, argv, timeout_s=timeout_s, mem_mb=mem_mb)
        t0 = time.monotonic()
        proc = subprocess.Popen(  # noqa: S603
            cmd,
            stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        assert proc.stdout is not None and proc.stderr is not None
        if stdin_data is not None:
            # kleine Datenmenge (z.B. Nonce): passt in den Pipe-Puffer, dann EOF
            assert proc.stdin is not None
            with contextlib.suppress(BrokenPipeError, OSError):
                proc.stdin.write(stdin_data.encode("utf-8"))
                proc.stdin.flush()
            with contextlib.suppress(BrokenPipeError, OSError):
                proc.stdin.close()
        out = _Capture(proc.stdout, max_output)
        err = _Capture(proc.stderr, max_output)
        out.start()
        err.start()
        timed_out = False
        reason: str | None = None
        deadline = t0 + timeout_s + 2
        try:
            while True:
                try:
                    proc.wait(timeout=0.05)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if time.monotonic() > deadline:
                    timed_out, reason = True, "timeout"
                    break
                if max(out.total, err.total) > _FLOOD_FACTOR * max_output:
                    reason = "output_limit"
                    break
        finally:
            if proc.poll() is None or reason:
                _kill_group(proc)
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)
        out.join(timeout=2)
        err.join(timeout=2)
        for s in (proc.stdout, proc.stderr):
            with contextlib.suppress(Exception):
                s.close()
        rc = proc.returncode
        duration = time.monotonic() - t0
        # CPU-Limit: Kernel schickt SIGXCPU/SIGKILL (bwrap meldet 128+sig); nur wenn die
        # Laufzeit das CPU-Limit erreicht hat, gilt es als Zeitüberschreitung.
        cpu_limit = math.ceil(timeout_s) + 1
        if (
            reason is None
            and rc in (128 + signal.SIGXCPU, 128 + signal.SIGKILL, -signal.SIGXCPU, -signal.SIGKILL)
            and duration >= cpu_limit - 0.3
        ):
            timed_out, reason = True, "cpu_limit"
        elif reason is None and rc is not None and rc < 0:
            reason = f"signal_{-rc}"
        return SandboxResult(
            returncode=rc,
            stdout=out.text(),
            stderr=err.text(),
            timed_out=timed_out,
            duration_s=duration,
            killed_reason=reason,
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
