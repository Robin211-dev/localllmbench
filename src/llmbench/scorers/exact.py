"""Scorer `exact`: normalisierter Textvergleich gegen Alternativen."""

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
from .normalize import extract_answer, norm_text


class ExactSpec(SpecModel):
    targets: list[str] = Field(min_length=1)
    fold_umlauts: bool = False
    marker: str = "Antwort"


@register("exact")
def score_exact(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(ExactSpec, spec)
    ans = extract_answer(clean_content(output), sp.marker)
    if ans is None:
        return format_error(f"Keine Zeile '{sp.marker}:' gefunden")
    got = norm_text(ans, sp.fold_umlauts)
    if got in {norm_text(t, sp.fold_umlauts) for t in sp.targets}:
        return correct("Antwort stimmt überein", ans)
    return wrong(f"'{ans}' entspricht keiner Zielantwort", ans)
