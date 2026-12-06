"""Scorer `regex`: Muster muss (nicht) im Text vorkommen."""

from __future__ import annotations

import re
from typing import Any, Literal, Self

from pydantic import model_validator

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
from .normalize import extract_answer

_FLAGS = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}


class RegexSpec(SpecModel):
    pattern: str
    flags: str = ""
    should_match: bool = True
    on: Literal["content", "answer"] = "content"

    @model_validator(mode="after")
    def _compilable(self) -> Self:
        bad = set(self.flags) - set(_FLAGS)
        if bad:
            raise ValueError(f"Unbekannte Flags: {''.join(sorted(bad))}")
        try:
            re.compile(self.pattern)
        except re.error as exc:
            raise ValueError(f"Ungültiges Muster: {exc}") from exc
        return self


@register("regex")
def score_regex(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(RegexSpec, spec)
    text = clean_content(output)
    if sp.on == "answer":
        answer = extract_answer(text)
        if answer is None:
            return format_error("Keine Zeile 'Antwort:' gefunden")
        text = answer
    flags = 0
    for f in sp.flags:
        flags |= _FLAGS[f]
    found = re.search(sp.pattern, text, flags) is not None
    if found == sp.should_match:
        return correct("Muster wie erwartet" if found else "Muster wie erwartet nicht vorhanden")
    return wrong("Muster fehlt" if sp.should_match else "Verbotenes Muster gefunden")
