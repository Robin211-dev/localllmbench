"""Scorer `date`: Datumsantwort (deutsche Formate oder ISO)."""

from __future__ import annotations

import datetime as dt
from typing import Any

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
from .normalize import extract_answer, parse_date_de


class DateSpec(SpecModel):
    target: dt.date
    marker: str = "Antwort"


@register("date")
def score_date(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(DateSpec, spec)
    ans = extract_answer(clean_content(output), sp.marker)
    if ans is None:
        return format_error(f"Keine Zeile '{sp.marker}:' gefunden")
    val = parse_date_de(ans)
    if val is None:
        return format_error(f"Kein gültiges Datum in '{ans}'", ans)
    if val == sp.target:
        return correct("Datum korrekt", val)
    return wrong(f"{val.isoformat()} statt {sp.target.isoformat()}", val)
