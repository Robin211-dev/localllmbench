"""Scorer `abstain`: Enthaltung (Markerwort) vs. Antwort."""

from __future__ import annotations

import math
import re
from typing import Any

from .base import (
    ModelOutput,
    Score,
    SpecModel,
    clean_content,
    correct,
    load_spec,
    register,
    wrong,
)
from .normalize import extract_answer, norm_text, parse_number_de


class AbstainSpec(SpecModel):
    should_abstain: bool
    marker: str = "UNBEKANNT"
    answer_targets: list[str] | None = None


@register("abstain")
def score_abstain(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(AbstainSpec, spec)
    text = clean_content(output)
    abstained = re.search(rf"(?<!\w){re.escape(sp.marker)}(?!\w)", text, re.IGNORECASE) is not None
    if sp.should_abstain:
        if abstained:
            return correct("Korrekt enthalten", True)
        return wrong("Hätte sich enthalten müssen, hat geantwortet", False)
    if abstained:
        return wrong("Hat sich enthalten, obwohl Antwort möglich war", True)
    if sp.answer_targets:
        # Bewertet wird die Antwortzeile (falls vorhanden), nicht der ganze Text.
        ans = extract_answer(text)
        region = ans if ans is not None else text
        if not any(_matches(region, t) for t in sp.answer_targets):
            return wrong("Keine Enthaltung, aber erwartete Antwort fehlt", False)
    return correct("Antwort gegeben", False)


_NUMERIC_TARGET = re.compile(r"[-−+]?[\d.,\s  ]+")


def _matches(region: str, target: str) -> bool:
    """Zahlenziele numerisch, sonst als ganzes Wort (kein Teilstring: „9“ ≠ „99999“)."""
    if _NUMERIC_TARGET.fullmatch(target.strip()):
        t_num = parse_number_de(target)
        r_num = parse_number_de(region)
        if t_num is not None and r_num is not None:
            return math.isclose(t_num, r_num, rel_tol=1e-9, abs_tol=1e-9)
    nt = norm_text(target, fold_umlauts=True)
    nr = norm_text(region, fold_umlauts=True)
    return re.search(rf"(?<!\w){re.escape(nt)}(?!\w)", nr) is not None
