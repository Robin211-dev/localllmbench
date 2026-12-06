"""Scorer `tool_ast`: Tool-Calls strukturell gegen Erwartung vergleichen."""

from __future__ import annotations

import json
import math
from typing import Any

from pydantic import Field

from .base import (
    ModelOutput,
    Score,
    SpecModel,
    Verdict,
    correct,
    format_error,
    load_spec,
    register,
    wrong,
)
from .normalize import norm_text, parse_number_de


class ExpectedCall(SpecModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolAstSpec(SpecModel):
    expected: list[ExpectedCall]
    order_matters: bool = False
    allow_extra_args: bool = False


def _num_eq(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def _is_num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def values_equal(exp: Any, act: Any, allow_extra: bool) -> bool:
    if exp is None:
        return act is None
    if isinstance(exp, bool):
        return isinstance(act, bool) and exp == act
    if _is_num(exp):
        if _is_num(act):
            return _num_eq(float(exp), float(act))
        if isinstance(act, str):
            parsed = parse_number_de(act)
            return parsed is not None and _num_eq(float(exp), parsed)
        return False
    if isinstance(exp, str):
        return isinstance(act, str) and norm_text(exp) == norm_text(act)
    if isinstance(exp, list):
        return (
            isinstance(act, list)
            and len(exp) == len(act)
            and all(values_equal(e, a, allow_extra) for e, a in zip(exp, act, strict=True))
        )
    if isinstance(exp, dict):
        return isinstance(act, dict) and args_equal(exp, act, allow_extra)
    return bool(exp == act)  # pragma: no cover - nur Nicht-JSON-Werte


def args_equal(exp: dict[str, Any], act: dict[str, Any], allow_extra: bool) -> bool:
    if allow_extra:
        if not set(exp) <= set(act):
            return False
    elif set(exp) != set(act):
        return False
    return all(values_equal(v, act[k], allow_extra) for k, v in exp.items())


def _parse_calls(calls: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]] | str:
    """Liste (Name, Argumente) oder Fehlertext."""
    parsed: list[tuple[str, dict[str, Any]]] = []
    for i, call in enumerate(calls):
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            return f"Tool-Call {i + 1} ohne function.name"
        raw = fn.get("arguments", {})
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                return f"Argumente von Tool-Call {i + 1} sind kein gültiges JSON"
        if not isinstance(raw, dict):
            return f"Argumente von Tool-Call {i + 1} sind kein Objekt"
        parsed.append((fn["name"], raw))
    return parsed


@register("tool_ast")
def score_tool_ast(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(ToolAstSpec, spec)
    if not sp.expected:
        if not output.tool_calls:
            return correct("Kein Tool-Aufruf, wie erwartet")
        return wrong(f"{len(output.tool_calls)} Tool-Aufruf(e), erwartet keiner")
    parsed = _parse_calls(output.tool_calls)
    if isinstance(parsed, str):
        return format_error(parsed)
    if not parsed:
        return wrong("Kein Tool-Aufruf, erwartet wurden Aufrufe")

    def match(e: ExpectedCall, a: tuple[str, dict[str, Any]]) -> bool:
        return e.name == a[0] and args_equal(e.args, a[1], sp.allow_extra_args)

    if sp.order_matters:
        hits = sum(1 for e, a in zip(sp.expected, parsed, strict=False) if match(e, a))
    else:
        used: set[int] = set()
        hits = 0
        for e in sp.expected:
            for j, a in enumerate(parsed):
                if j not in used and match(e, a):
                    used.add(j)
                    hits += 1
                    break
    total = max(len(sp.expected), len(parsed))
    if hits == total:
        return correct("Alle Tool-Aufrufe stimmen", parsed)
    detail = f"{hits} von {len(sp.expected)} erwarteten Aufrufen korrekt"
    if len(parsed) != len(sp.expected):
        detail += f", {len(parsed)} Aufrufe statt {len(sp.expected)}"
    return Score(Verdict.WRONG, hits / total, detail, parsed)
