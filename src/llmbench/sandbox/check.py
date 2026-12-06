"""Verfügbarkeitsprüfung der Sandbox."""

from __future__ import annotations

import functools
import shutil

from .runner import host_python, python_cmd, run_in_sandbox


@functools.cache
def sandbox_available() -> tuple[bool, str]:
    for tool in ("bwrap", "prlimit"):
        if shutil.which(tool) is None:
            return False, f"{tool} nicht gefunden"
    if not host_python().is_file():
        return False, f"Python nicht gefunden: {host_python()}"
    try:
        res = run_in_sandbox({}, [*python_cmd(), "-c", "print('ok')"], timeout_s=10)
    except Exception as exc:  # noqa: BLE001
        return False, f"Sandbox-Start fehlgeschlagen: {exc}"
    if res.returncode == 0 and res.stdout.strip() == "ok":
        return True, "bwrap ok"
    return False, f"bwrap-Testlauf fehlgeschlagen (rc={res.returncode}): {res.stderr.strip()[:200]}"
