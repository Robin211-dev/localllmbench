"""Scorer `mutation_tests`: Modell schreibt Tests; sie müssen Mutanten töten."""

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
    format_error,
    load_spec,
    register,
    wrong,
)
from .unit_tests import extract_code

_HAS_TEST = re.compile(r"^[ \t]*def[ \t]+test_\w*\(", re.MULTILINE)


class MutationTestsSpec(SpecModel):
    original: str
    mutants: list[str]
    min_killed: float = 1.0


@register("mutation_tests")
def score_mutation_tests(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(MutationTestsSpec, spec)
    if not sp.mutants:
        raise ValueError("Ungültige Scorer-Spec: mutants darf nicht leer sein")
    code = extract_code(clean_content(output))
    if code is None:
        return format_error("kein Testcode gefunden")
    if not _HAS_TEST.search(code):
        return format_error("keine test_-Funktion im Testcode")
    base = run_tests(sp.original, code)
    if base.status != "ok" or base.passed != base.total:
        why = f"{base.status} {base.passed}/{base.total} {base.message}".strip()
        return wrong(
            f"Tests schlagen am Original fehl ({why})",
            {"original": base.status, "killed": 0, "total": len(sp.mutants)},
        )
    killed = 0
    for mutant in sp.mutants:
        r = run_tests(mutant, code)
        if r.status != "ok" or r.passed < r.total:
            killed += 1
    n = len(sp.mutants)
    ratio = killed / n
    extracted = {"original": "ok", "killed": killed, "total": n}
    detail = f"{killed}/{n} Mutanten getötet"
    if ratio >= sp.min_killed:
        return Score(Verdict.CORRECT, ratio, detail, extracted)
    return Score(Verdict.WRONG, ratio, detail, extracted)
