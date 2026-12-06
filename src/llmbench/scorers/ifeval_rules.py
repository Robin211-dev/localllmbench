"""Scorer `ifeval_rules`: formale Regeln, deterministisch prüfbar."""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal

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

_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_BULLET = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)


def count_words(text: str) -> int:
    return len(_WORD.findall(text))


class MaxWords(SpecModel):
    type: Literal["max_words"]
    n: int = Field(ge=0)


class MinWords(SpecModel):
    type: Literal["min_words"]
    n: int = Field(ge=0)


class ExactBullets(SpecModel):
    type: Literal["exact_bullets"]
    n: int = Field(ge=0)


class MustInclude(SpecModel):
    type: Literal["must_include"]
    words: list[str] = Field(min_length=1)


class MustExclude(SpecModel):
    type: Literal["must_exclude"]
    words: list[str] = Field(min_length=1)


class StartsWith(SpecModel):
    type: Literal["starts_with"]
    text: str


class EndsWith(SpecModel):
    type: Literal["ends_with"]
    text: str


class NoChar(SpecModel):
    type: Literal["no_char"]
    char: str = Field(min_length=1, max_length=1)


class Paragraphs(SpecModel):
    type: Literal["paragraphs"]
    n: int = Field(ge=1)


class MaxSentences(SpecModel):
    type: Literal["max_sentences"]
    n: int = Field(ge=1)


class JsonOnly(SpecModel):
    type: Literal["json_only"]


Rule = Annotated[
    MaxWords
    | MinWords
    | ExactBullets
    | MustInclude
    | MustExclude
    | StartsWith
    | EndsWith
    | NoChar
    | Paragraphs
    | MaxSentences
    | JsonOnly,
    Field(discriminator="type"),
]


class IfevalSpec(SpecModel):
    rules: list[Rule] = Field(min_length=1)


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE) is not None


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _check(rule: Any, text: str) -> str | None:
    """None wenn erfüllt, sonst kurze Beschreibung der Verletzung."""
    match rule:
        case MaxWords():
            n = count_words(text)
            return None if n <= rule.n else f"max_words({rule.n}): {n} Wörter"
        case MinWords():
            n = count_words(text)
            return None if n >= rule.n else f"min_words({rule.n}): {n} Wörter"
        case ExactBullets():
            n = len(_BULLET.findall(text))
            return None if n == rule.n else f"exact_bullets({rule.n}): {n} Aufzählungspunkte"
        case MustInclude():
            miss = [w for w in rule.words if not _has_word(text, w)]
            return None if not miss else f"must_include: fehlt {', '.join(miss)}"
        case MustExclude():
            hit = [w for w in rule.words if _has_word(text, w)]
            return None if not hit else f"must_exclude: enthält {', '.join(hit)}"
        case StartsWith():
            return None if text.startswith(rule.text) else f"starts_with('{rule.text}')"
        case EndsWith():
            return None if text.endswith(rule.text) else f"ends_with('{rule.text}')"
        case NoChar():
            return None if rule.char not in text else f"no_char('{rule.char}')"
        case Paragraphs():
            n = len([p for p in re.split(r"\n\s*\n", text) if p.strip()])
            return None if n == rule.n else f"paragraphs({rule.n}): {n} Absätze"
        case MaxSentences():
            n = len([s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()])
            return None if n <= rule.n else f"max_sentences({rule.n}): {n} Sätze"
        case _:
            return None if _is_json(text) else "json_only: kein gültiges JSON"


@register("ifeval_rules")
def score_ifeval_rules(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(IfevalSpec, spec)
    text = clean_content(output)
    if not text:
        return format_error("Leere Antwort")
    violations = [v for r in sp.rules if (v := _check(r, text)) is not None]
    if not violations:
        return correct("Alle Regeln erfüllt")
    ratio = (len(sp.rules) - len(violations)) / len(sp.rules)
    return wrong("Verletzt: " + "; ".join(violations), None, ratio)
