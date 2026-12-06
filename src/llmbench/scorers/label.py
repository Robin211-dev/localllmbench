"""Scorer `label`: Antwort muss eines der erlaubten Labels sein."""

from __future__ import annotations

from typing import Any, Self

from pydantic import Field, model_validator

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


def _n(s: str) -> str:
    return norm_text(s, fold_umlauts=True)


class LabelSpec(SpecModel):
    labels: list[str] = Field(min_length=1)
    target: str
    marker: str = "Antwort"

    @model_validator(mode="after")
    def _target_in_labels(self) -> Self:
        if _n(self.target) not in {_n(x) for x in self.labels}:
            raise ValueError("target muss in labels enthalten sein")
        return self


@register("label")
def score_label(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(LabelSpec, spec)
    ans = extract_answer(clean_content(output), sp.marker)
    if ans is None:
        return format_error(f"Keine Zeile '{sp.marker}:' gefunden")
    got = _n(ans)
    if got not in {_n(x) for x in sp.labels}:
        return format_error(f"'{ans}' ist kein gültiges Label", ans)
    if got != _n(sp.target):
        return wrong(f"Label '{ans}' statt '{sp.target}'", ans)
    return correct("Label korrekt", ans)
