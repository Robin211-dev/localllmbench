"""Harness: führt `test_*`-Funktionen aus `tests_hidden.py` gegen `solution.py` aus.

Sicherheitsdesign: Der Elternprozess (kennt die Nonce) importiert NIE Modell-Code. Er
bekommt die Nonce per stdin (nicht argv), schließt stdin, setzt `PR_SET_DUMPABLE=0`
(Kindprozesse können `/proc/<ppid>/{mem,environ,fd}` nicht lesen), listet die Tests per
`ast` und startet je Test einen Kindprozess `python -I -c <runner>`. Kind-stdout wird
verworfen; nur der Elternprozess schreibt am Ende die Zeile `<<NONCE>>{json}`.
Ergebnis eines Tests = Exit-Code des Kindes (0 bestanden). Grenze: Modell-Code im
Kindprozess kann sich per ctypes/libc `_exit(0)` selbst als bestanden ausgeben (naives
`os._exit` wird im Runner abgefangen); das betrifft nur den eigenen Kindlauf.
"""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass, field
from typing import Any

from .runner import SandboxResult, python_cmd, run_in_sandbox

# Exit-Codes des Kind-Runners (Phase "load" und "test")
RUNNER_SOURCE = r"""
import os, sys
_exit = os._exit
os._exit = lambda *a, **k: _exit(97)  # naives os._exit(0) aus Modell-Code zaehlt als Fehler
mode, name, entry = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = sys.argv[:1]
sys.path.insert(0, "/work")


def die(code, exc):
    try:
        msg = type(exc).__name__ + ": " + str(exc)[:200]
        sys.stderr.write(msg.replace("\n", " ") + "\n")
        sys.stderr.flush()
    finally:
        _exit(code)


try:
    with open("/work/solution.py", encoding="utf-8") as fh:
        compile(fh.read(), "solution.py", "exec")
except SyntaxError as exc:
    die(3, exc)
try:
    import solution
except BaseException as exc:
    die(4, exc)
if entry and not callable(getattr(solution, entry, None)):
    die(5, Exception(entry[:200]))
try:
    import tests_hidden
except BaseException as exc:
    die(6, exc)
if mode == "test":
    try:
        getattr(tests_hidden, name)()
    except BaseException as exc:
        die(1, exc)
_exit(0)
"""

HARNESS_SOURCE = (
    r"""
import ast, ctypes, json, os, signal, subprocess, sys, tempfile, time

_nonce = sys.stdin.readline().strip()
sys.stdin.close()
os.close(0)
if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
    os._exit(2)
_budget = float(sys.argv[1])
_entry = sys.argv[2]
_RUNNER = """
    + "RUNNER_PLACEHOLDER"
    + r"""
_PY = [sys.executable, "-I", "-c", _RUNNER]
_LOAD = {3: "syntax_error", 4: "import_error", 5: "missing_entrypoint", 6: "tests_error"}
_t0 = time.monotonic()


def _emit(obj):
    sys.stdout.write("\n<<" + _nonce + ">>" + json.dumps(obj) + "\n")
    sys.stdout.flush()


def _child(mode, name, limit):
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            _PY + [mode, name, _entry],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=err,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=limit)
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait()
        size = err.seek(0, 2)
        err.seek(max(0, size - 400))
        text = err.read().decode("utf-8", "replace").strip()
    last = text.splitlines()[-1][:200] if text else ""
    return rc, timed_out, last


def _split(last):
    et, _, msg = last.partition(": ")
    return {"error_type": et or "Error", "message": msg}


def _left():
    return _budget - (time.monotonic() - _t0)


try:
    with open("/work/tests_hidden.py", encoding="utf-8") as fh:
        _tree = ast.parse(fh.read())
except SyntaxError as exc:
    _emit({"status": "tests_error", "error_type": "SyntaxError", "message": str(exc)[:200]})
    sys.exit(0)
_names = []
for _n in _tree.body:
    if isinstance(_n, ast.FunctionDef) and _n.name.startswith("test_") and _n.name not in _names:
        _names.append(_n.name)

_rc, _to, _last = _child("load", "", max(1.0, _left() / (len(_names) + 1)))
if _to:
    _emit({"status": "timeout", "message": "import"})
    sys.exit(0)
if _rc != 0:
    _emit({"status": _LOAD.get(_rc, "import_error"), **_split(_last)})
    sys.exit(0)
_results = []
for _i, _name in enumerate(_names):
    _rc, _to, _last = _child("test", _name, max(1.0, _left() / (len(_names) - _i)))
    if _to:
        _results.append({"name": _name, "ok": False, "error_type": "Timeout", "message": ""})
    elif _rc == 0:
        _results.append({"name": _name, "ok": True})
    else:
        _results.append({"name": _name, "ok": False, **_split(_last)})
_emit({
    "status": "ok",
    "results": _results,
    "total": len(_results),
    "passed": sum(1 for r in _results if r["ok"]),
    "duration_s": round(time.monotonic() - _t0, 4),
})
"""
).replace("RUNNER_PLACEHOLDER", repr(RUNNER_SOURCE))


def new_nonce() -> str:
    return secrets.token_hex(16)


def parse_marked(stdout: str, nonce: str) -> dict[str, Any] | None:
    """Letzte Zeile mit exakt `<<nonce>>` + JSON-Objekt; andere Zeilen werden ignoriert."""
    prefix = f"<<{nonce}>>"
    for line in reversed(stdout.splitlines()):
        if line.startswith(prefix):
            try:
                data = json.loads(line[len(prefix) :])
            except ValueError:
                return None
            return data if isinstance(data, dict) else None
    return None


@dataclass(frozen=True)
class HarnessResult:
    # ok | syntax_error | import_error | tests_error | missing_entrypoint | timeout | no_result
    status: str
    passed: int = 0
    total: int = 0
    message: str = ""
    results: list[dict[str, Any]] = field(default_factory=list)
    sandbox: SandboxResult | None = None


def run_tests(
    solution: str,
    tests: str,
    *,
    entrypoint: str = "",
    timeout_s: float = 10,
    mem_mb: int = 512,
) -> HarnessResult:
    nonce = new_nonce()
    res = run_in_sandbox(
        {"solution.py": solution, "tests_hidden.py": tests, "harness.py": HARNESS_SOURCE},
        [*python_cmd(), "harness.py", str(timeout_s), entrypoint],
        timeout_s=timeout_s,
        mem_mb=mem_mb,
        stdin_data=nonce + "\n",
    )
    if res.timed_out:
        return HarnessResult("timeout", message=res.killed_reason or "timeout", sandbox=res)
    data = parse_marked(res.stdout, nonce)
    if data is None:
        tail = res.stderr.strip().splitlines()[-1:] or [""]
        return HarnessResult(
            "no_result",
            message=f"rc={res.returncode} {res.killed_reason or ''} {tail[0][:200]}".strip(),
            sandbox=res,
        )
    status = str(data.get("status", "no_result"))
    msg = ": ".join(str(data[k]) for k in ("error_type", "message") if k in data)
    if status != "ok":
        return HarnessResult(status, message=msg, sandbox=res)
    raw = data.get("results", [])
    results = [r for r in raw if isinstance(r, dict)] if isinstance(raw, list) else []
    total, passed = len(results), sum(1 for r in results if r.get("ok") is True)
    if total == 0:
        return HarnessResult("tests_error", message="keine test_-Funktionen", sandbox=res)
    if any(r.get("error_type") == "Timeout" for r in results):
        return HarnessResult("timeout", passed, total, "Test-Zeitlimit", results, res)
    return HarnessResult("ok", passed, total, results=results, sandbox=res)
