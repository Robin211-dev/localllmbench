"""Scorer `number`: numerische Antwort mit Toleranz."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from .base import (
    ModelOutput,
    Score,
    SpecModel,
    clean_content,
    correct,
    format_error,
    load_spec,
    register,
    wrong,
)
from .normalize import extract_answer, parse_number_de


class NumberSpec(SpecModel):
    target: float
    abs_tol: float = Field(default=0.0, ge=0)
    rel_tol: float = Field(default=0.0, ge=0)
    marker: str = "Antwort"


def within(value: float, target: float, abs_tol: float = 0.0, rel_tol: float = 0.0) -> bool:
    tol = max(abs_tol, rel_tol * abs(target), 1e-9)
    return abs(value - target) <= tol


@register("number")
def score_number(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(NumberSpec, spec)
    ans = extract_answer(clean_content(output), sp.marker)
    if ans is None:
        return format_error(f"Keine Zeile '{sp.marker}:' gefunden")
    val = parse_number_de(ans)
    if val is None:
        return format_error(f"Keine eindeutige Zahl in '{ans}'", ans)
    if within(val, sp.target, sp.abs_tol, sp.rel_tol):
        return correct("Zahl korrekt", val)
    return wrong(f"{val} statt {sp.target}", val)
