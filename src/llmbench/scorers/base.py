"""Gemeinsame Schnittstelle der Scorer: Verdict, Score, ModelOutput, Registry."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError


class Verdict(StrEnum):
    CORRECT = "correct"
    WRONG = "wrong"
    FORMAT_ERROR = "format_error"


@dataclass(frozen=True)
class Score:
    verdict: Verdict
    points: float
    detail: str
    extracted: object | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.points <= 1.0:
            raise ValueError(f"points muss in 0..1 liegen, war {self.points}")


@dataclass(frozen=True)
class ModelOutput:
    content: str
    thinking: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class SpecModel(BaseModel):
    """Basis aller Scorer-Specs: unbekannte Felder sind ein Aufgabenfehler."""

    model_config = ConfigDict(extra="forbid")


ScorerFn = Callable[[ModelOutput, dict[str, Any]], Score]

SCORERS: dict[str, ScorerFn] = {}

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_TAIL = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)


def clean_content(output: ModelOutput) -> str:
    """Nur `content` zählt; <think>-Blöcke werden entfernt (thinking nie)."""
    text = output.content
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text.lower():  # nur schließendes Tag: alles davor war Denken
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    text = _THINK_OPEN_TAIL.sub("", text)  # nie geschlossener Block
    return text.strip()


def load_spec[M: SpecModel](model: type[M], spec: dict[str, Any]) -> M:
    """Validiert die spec; Fehler -> ValueError (Fehler der Aufgabe, nicht des Modells)."""
    try:
        return model.model_validate(spec)
    except ValidationError as exc:
        raise ValueError(f"Ungültige Scorer-Spec: {exc}") from exc


def register(name: str) -> Callable[[ScorerFn], ScorerFn]:
    def deco(fn: ScorerFn) -> ScorerFn:
        if name in SCORERS:
            raise ValueError(f"Scorer doppelt registriert: {name}")
        SCORERS[name] = fn
        return fn

    return deco


def score(name: str, output: ModelOutput, spec: dict[str, Any]) -> Score:
    try:
        fn = SCORERS[name]
    except KeyError:
        raise ValueError(f"Unbekannter Scorer: {name}") from None
    return fn(output, spec)


def correct(detail: str, extracted: object | None = None) -> Score:
    return Score(Verdict.CORRECT, 1.0, detail, extracted)


def wrong(detail: str, extracted: object | None = None, points: float = 0.0) -> Score:
    return Score(Verdict.WRONG, points, detail, extracted)


def format_error(detail: str, extracted: object | None = None) -> Score:
    return Score(Verdict.FORMAT_ERROR, 0.0, detail, extracted)
