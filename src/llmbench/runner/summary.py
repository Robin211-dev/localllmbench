"""Auswertung von results.jsonl: Genauigkeit mit Wilson-Intervall je (Modell, Bereich)."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from rich.table import Table

from llmbench.manifest import write_json_atomic
from llmbench.runner.quality import load_results

Z95 = 1.959964
MIN_ITEMS = 50
VERDICTS = ("correct", "wrong", "format_error", "task_error", "error", "unsupported")


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {v: sum(1 for r in rows if r.get("verdict") == v) for v in VERDICTS}
    graded = counts["correct"] + counts["wrong"] + counts["format_error"]
    ci = wilson(counts["correct"], graded)
    pts = [float(r["points"]) for r in rows if r.get("verdict") in VERDICTS[:3]]
    tps = [float(r["decode_tps"]) for r in rows if r.get("decode_tps") is not None]
    n = len(rows)
    return {
        "n": n,
        **counts,
        "accuracy": counts["correct"] / graded if graded else None,
        "ci_low": ci[0] if ci else None,
        "ci_high": ci[1] if ci else None,
        "mean_points": statistics.fmean(pts) if pts else None,
        "truncated_share": sum(1 for r in rows if r.get("truncated")) / n if n else None,
        "median_decode_tps": statistics.median(tps) if tps else None,
        "explorative": n < MIN_ITEMS,
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    last: dict[tuple[str, str], dict[str, Any]] = {}
    for r in records:
        if r.get("phase") == "item":
            last[(r["model"], r["item_id"])] = r  # spätere Datensätze (Wiederholung) gewinnen
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (model, _), r in last.items():
        by_model[model].append(r)
    out: dict[str, Any] = {"models": {}}
    for model, rows in by_model.items():
        areas: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            areas[r["area"]].append(r)
        out["models"][model] = {
            "total": _stats(rows),
            "areas": {a: _stats(rs) for a, rs in sorted(areas.items())},
        }
    return out


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    write_json_atomic(path, summary)


def load_summary(run_dir: Path) -> dict[str, Any]:
    return summarize(load_results(run_dir / "results.jsonl"))


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.1f}".replace(".", ",") + " %"


def _num(v: float | None, digits: int = 2) -> str:
    return "-" if v is None else f"{v:.{digits}f}".replace(".", ",")


def render_table(summary: dict[str, Any]) -> Table:
    t = Table(title="Qualität (Genauigkeit mit Wilson-95-%-Intervall)")
    for col in ("Modell", "Bereich"):
        t.add_column(col)
    for col in (
        "n",
        "richtig",
        "falsch",
        "Formatfehler",
        "Aufgabenfehler",
        "Fehler",
        "nicht unterstützt",
        "Genauigkeit",
        "95-%-Intervall",
        "Ø Punkte",
        "abgeschnitten",
        "Decode tok/s (Median)",
    ):
        t.add_column(col, justify="right")
    t.add_column("explorativ")
    for model, m in summary["models"].items():
        rows = [("gesamt", m["total"])] + list(m["areas"].items())
        for area, s in rows:
            ci = "-" if s["ci_low"] is None else f"[{_pct(s['ci_low'])}; {_pct(s['ci_high'])}]"
            t.add_row(
                model,
                area,
                str(s["n"]),
                str(s["correct"]),
                str(s["wrong"]),
                str(s["format_error"]),
                str(s["task_error"]),
                str(s["error"]),
                str(s.get("unsupported", 0)),
                _pct(s["accuracy"]),
                ci,
                _num(s["mean_points"]),
                _pct(s["truncated_share"]),
                _num(s["median_decode_tps"], 1),
                "ja" if s["explorative"] else "nein",
            )
    return t
