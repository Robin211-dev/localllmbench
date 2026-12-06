"""Scorer `key_facts`: Pflichtfakten (mit Alternativen), Fallen, Wortlimit."""

from __future__ import annotations

from typing import Any

from pydantic import Field, field_validator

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
from .ifeval_rules import count_words
from .normalize import norm_text


class KeyFactsSpec(SpecModel):
    facts: list[list[str]] = Field(min_length=1)
    traps: list[str] = Field(default_factory=list)
    min_recall: float = Field(default=1.0, ge=0, le=1)
    max_words: int | None = Field(default=None, ge=0)

    @field_validator("facts")
    @classmethod
    def _no_empty_alternatives(cls, v: list[list[str]]) -> list[list[str]]:
        if any(not alts for alts in v):
            raise ValueError("Jeder Fakt braucht mindestens eine Alternative")
        return v


def _n(s: str) -> str:
    return norm_text(s, fold_umlauts=True)


@register("key_facts")
def score_key_facts(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(KeyFactsSpec, spec)
    text = clean_content(output)
    if not text:
        return format_error("Leere Antwort")
    hay = _n(text)
    hits = [any(_n(a) in hay for a in alts) for alts in sp.facts]
    recall = sum(hits) / len(hits)
    problems: list[str] = []
    if recall < sp.min_recall:
        missing = [alts[0] for alts, h in zip(sp.facts, hits, strict=True) if not h]
        problems.append(f"Recall {recall:.2f} < {sp.min_recall:.2f}, fehlt: {'; '.join(missing)}")
    fallen = [t for t in sp.traps if _n(t) in hay]
    if fallen:
        problems.append(f"Falle enthalten: {', '.join(fallen)}")
    words = count_words(text)
    if sp.max_words is not None and words > sp.max_words:
        problems.append(f"{words} Wörter > {sp.max_words}")
    if problems:
        return wrong("; ".join(problems), recall, recall)
    return Score(Verdict.CORRECT, recall, f"Recall {recall:.2f}, keine Fallen", recall)
