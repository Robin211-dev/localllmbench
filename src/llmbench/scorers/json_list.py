"""Scorer `json_list`: JSON-Array von Objekten, Elemente und Felder einzeln geprüft."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import Field, field_validator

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
from .json_fields import FieldSpec, _field_ok

_FENCE = re.compile(r"```(?:json)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class JsonListSpec(SpecModel):
    items: list[dict[str, FieldSpec]] = Field(min_length=1)
    order_matters: bool = True

    @field_validator("items")
    @classmethod
    def _no_empty_item(cls, v: list[dict[str, FieldSpec]]) -> list[dict[str, FieldSpec]]:
        if any(not it for it in v):
            raise ValueError("Jedes Element braucht mindestens ein Feld")
        return v


def _balanced_array(text: str) -> str | None:
    start = text.find("[")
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
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_json_array(content: str) -> list[Any] | None:
    """Fence-Inhalt, sonst erster balancierter [...]-Block; None bei Fehlern."""
    fence = _FENCE.search(content)
    raw = fence.group(1).strip() if fence else _balanced_array(content)
    if raw is None:
        return None
    try:
        arr = json.loads(raw)
    except ValueError:
        return None
    return arr if isinstance(arr, list) else None


def _hits(exp: dict[str, FieldSpec], act: dict[str, Any]) -> int:
    return sum(1 for k, fs in exp.items() if k in act and _field_ok(fs, act[k]))


def _pairs(
    exp: list[dict[str, FieldSpec]], act: list[dict[str, Any]], ordered: bool
) -> tuple[int, set[int]]:
    """(korrekte Felder, zugeordnete Ist-Indizes): index-weise bzw. greedy beste Paare."""
    if ordered:
        n = min(len(exp), len(act))
        return sum(_hits(exp[i], act[i]) for i in range(n)), set(range(n))
    cand = sorted(
        ((_hits(e, a), i, j) for i, e in enumerate(exp) for j, a in enumerate(act)),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    used_e: set[int] = set()
    used_a: set[int] = set()
    total = 0
    for h, i, j in cand:
        if i in used_e or j in used_a:
            continue
        used_e.add(i)
        used_a.add(j)
        total += h
    return total, used_a


@register("json_list")
def score_json_list(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(JsonListSpec, spec)
    arr = extract_json_array(clean_content(output))
    if arr is None:
        return format_error("Kein gültiges JSON-Array gefunden")
    if not all(isinstance(el, dict) for el in arr):
        return format_error("Array enthält Elemente, die keine Objekte sind", arr)
    expected_fields = sum(len(e) for e in sp.items)
    hits, matched = _pairs(sp.items, arr, sp.order_matters)
    extra_fields = sum(len(a) for j, a in enumerate(arr) if j not in matched)
    denom = expected_fields + extra_fields
    if hits == expected_fields and len(arr) == len(sp.items):
        return correct("Alle Elemente und Felder korrekt", arr)
    detail = f"{hits} von {denom} Feldern korrekt"
    if len(arr) != len(sp.items):
        detail += f"; {len(arr)} statt {len(sp.items)} Elemente"
    return wrong(detail, arr, hits / denom)
