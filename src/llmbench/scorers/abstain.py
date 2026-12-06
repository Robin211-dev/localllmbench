"""Scorer `abstain`: Enthaltung (Markerwort) vs. Antwort."""

from __future__ import annotations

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
from .normalize import norm_text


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
        hay = norm_text(text, fold_umlauts=True)
        if not any(norm_text(t, fold_umlauts=True) in hay for t in sp.answer_targets):
            return wrong("Keine Enthaltung, aber erwartete Antwort fehlt", False)
    return correct("Antwort gegeben", False)
