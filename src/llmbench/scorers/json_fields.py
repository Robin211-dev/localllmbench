"""Scorer `json_fields`: JSON-Objekt aus der Antwort, Felder einzeln geprüft."""

from __future__ import annotations

import json
import re
from typing import Any, Literal, Self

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
from .normalize import norm_text, parse_date_de, parse_number_de
from .number import within

_FENCE = re.compile(r"```(?:json)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class FieldSpec(SpecModel):
    type: Literal["str", "number", "date", "bool", "null"]
    value: Any = None
    abs_tol: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _value_matches_type(self) -> Self:
        v, t = self.value, self.type
        ok = {
            "str": isinstance(v, str),
            "number": isinstance(v, int | float) and not isinstance(v, bool),
            "date": isinstance(v, str) and parse_date_de(v) is not None,
            "bool": isinstance(v, bool),
            "null": v is None,
        }[t]
        if not ok:
            raise ValueError(f"value passt nicht zu type '{t}'")
        return self


class JsonFieldsSpec(SpecModel):
    fields: dict[str, FieldSpec] = Field(min_length=1)


def _balanced_block(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_json_object(content: str) -> dict[str, Any] | None:
    """Fence-Inhalt, sonst erster balancierter {…}-Block; None bei Fehlern."""
    fence = _FENCE.search(content)
    raw = fence.group(1).strip() if fence else _balanced_block(content)
    if raw is None:
        return None
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _field_ok(fs: FieldSpec, actual: Any) -> bool:
    match fs.type:
        case "str":
            return isinstance(actual, str) and norm_text(actual) == norm_text(fs.value)
        case "number":
            if isinstance(actual, bool):
                return False
            if isinstance(actual, str):
                num = parse_number_de(actual)
            elif isinstance(actual, int | float):
                num = float(actual)
            else:
                return False
            return num is not None and within(num, float(fs.value), fs.abs_tol)
        case "date":
            return isinstance(actual, str) and parse_date_de(actual) == parse_date_de(fs.value)
        case "bool":
            return isinstance(actual, bool) and actual == fs.value
        case _:
            return actual is None


@register("json_fields")
def score_json_fields(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(JsonFieldsSpec, spec)
    obj = extract_json_object(clean_content(output))
    if obj is None:
        return format_error("Kein gültiges JSON-Objekt gefunden")
    bad = [k for k, fs in sp.fields.items() if k not in obj or not _field_ok(fs, obj[k])]
    ratio = (len(sp.fields) - len(bad)) / len(sp.fields)
    if not bad:
        return correct("Alle Felder korrekt", obj)
    return wrong(f"Falsche oder fehlende Felder: {', '.join(bad)}", obj, ratio)
