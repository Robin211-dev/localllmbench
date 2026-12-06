"""Scorer `end_state`: Endzustand (z. B. Dateisystem/DB) gegen Erwartung."""

from __future__ import annotations

from typing import Any

from .base import ModelOutput, Score, SpecModel, Verdict, load_spec, register

Path = tuple[str | int, ...]


class EndStateSpec(SpecModel):
    actual: dict[str, Any]
    expected: dict[str, Any]


def _flatten(value: Any, path: Path = ()) -> dict[Path, Any]:
    if isinstance(value, dict) and value:
        out: dict[Path, Any] = {}
        for k, v in value.items():
            out.update(_flatten(v, (*path, str(k))))
        return out
    if isinstance(value, list) and value:
        out = {}
        for i, v in enumerate(value):
            out.update(_flatten(v, (*path, i)))
        return out
    return {path: value}


def _leaf_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    return bool(a == b)


def score_state(actual: dict[str, Any], expected: dict[str, Any]) -> Score:
    """Anteil übereinstimmender Blattwerte; zusätzliche Blätter im Ist-Zustand zählen als Fehler."""
    exp, act = _flatten(expected), _flatten(actual)
    paths = list(exp) + [p for p in act if p not in exp]
    bad = [p for p in paths if p not in exp or p not in act or not _leaf_eq(exp[p], act[p])]
    points = (len(paths) - len(bad)) / len(paths)
    if not bad:
        return Score(Verdict.CORRECT, 1.0, "Endzustand stimmt", actual)
    shown = ", ".join("/".join(map(str, p)) or "(Wurzel)" for p in bad[:5])
    return Score(Verdict.WRONG, points, f"{len(bad)} abweichende Werte: {shown}", actual)


@register("end_state")
def score_end_state(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(EndStateSpec, spec)
    return score_state(sp.actual, sp.expected)
