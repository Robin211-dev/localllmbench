"""Scorer `unit_tests`: Modell-Code läuft gegen versteckte Tests (in der Sandbox)."""

from __future__ import annotations

import re
from typing import Any

from ..sandbox import run_tests
from .base import (
    ModelOutput,
    Score,
    SpecModel,
    Verdict,
    clean_content,
    correct,
    format_error,
    load_spec,
    register,
    wrong,
)

_FENCE = re.compile(r"```[ \t]*([\w+-]*)[^\n]*\n(.*?)```", re.DOTALL)
_PY_LANGS = {"python", "py", "python3"}
_CODE_START = ("def ", "import ", "from ")


class UnitTestsSpec(SpecModel):
    tests: str
    entrypoint: str
    timeout_s: float = 10
    mem_mb: int = 512


def extract_code(text: str) -> str | None:
    """Letzter python/py-Fence, sonst letzter Fence, sonst ganzer Text mit Code-Beginn."""
    fences: list[tuple[str, str]] = [
        (str(lang).lower(), str(body)) for lang, body in _FENCE.findall(text) if str(body).strip()
    ]
    py = [body for lang, body in fences if lang in _PY_LANGS]
    if py:
        return py[-1]
    if fences:
        return fences[-1][1]
    stripped = text.strip()
    if stripped.startswith(_CODE_START):
        return stripped
    return None


@register("unit_tests")
def score_unit_tests(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(UnitTestsSpec, spec)
    code = extract_code(clean_content(output))
    if code is None:
        return format_error("kein Code gefunden")
    res = run_tests(
        code, sp.tests, entrypoint=sp.entrypoint, timeout_s=sp.timeout_s, mem_mb=sp.mem_mb
    )
    extracted = {"status": res.status, "passed": res.passed, "total": res.total}
    if res.status == "ok":
        points = res.passed / res.total
        if res.passed == res.total:
            return correct(f"passed {res.passed}/{res.total}", extracted)
        failed = next((r for r in res.results if not r.get("ok")), {})
        info = (
            f"passed {res.passed}/{res.total}; erster Fehler: "
            f"{failed.get('name')}: {failed.get('error_type')}"
        )
        return Score(Verdict.WRONG, points, info, extracted)
    return wrong(f"{res.status}: {res.message}".rstrip(": "), extracted)
