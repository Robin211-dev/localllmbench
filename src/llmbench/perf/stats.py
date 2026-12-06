"""Statistik über perf.jsonl (nur phase == "measure")."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from rich.table import Table


def load_records(path: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs


def _dist(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "q25": None, "q75": None, "cv": None}
    med = statistics.median(values)
    if len(values) >= 2:
        q = statistics.quantiles(values, n=4, method="inclusive")
        q25, q75 = q[0], q[2]
        mean = statistics.fmean(values)
        cv = statistics.stdev(values) / mean if mean else None
    else:
        q25 = q75 = values[0]
        cv = None
    return {"median": med, "q25": q25, "q75": q75, "cv": cv}


def _vals(rows: list[dict[str, Any]], f: Any) -> list[float]:
    out: list[float] = []
    for r in rows:
        v = f(r)
        if v is not None:
            out.append(float(v))
    return out


def _ratio(r: dict[str, Any]) -> float | None:
    t, w = r.get("total_duration_ns"), r.get("wall_total_ns")
    return t / w if t is not None and w else None


def _ms(r: dict[str, Any]) -> float | None:
    v = r.get("ttft_wall_ns")
    return None if v is None else v / 1e6


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("phase") != "measure" or not r.get("cell"):
            continue
        c = r["cell"]
        groups[(r["model"], c["prompt_tokens"], c["output_tokens"])].append(r)
    rows: list[dict[str, Any]] = []
    for (model, pt, ot), rs in sorted(groups.items()):
        pe = _vals(rs, lambda r: r.get("prompt_eval_count"))
        ec = _vals(rs, lambda r: r.get("eval_count"))
        shorts = [bool(r.get("output_short")) for r in rs]
        plaus = _vals(rs, _ratio)
        rows.append(
            {
                "model": model,
                "prompt_tokens": pt,
                "output_tokens": ot,
                "n": len(rs),
                "prefill_tps": _dist(_vals(rs, lambda r: r.get("prefill_tps"))),
                "decode_tps": _dist(_vals(rs, lambda r: r.get("decode_tps"))),
                "ttft_ms": _dist(_vals(rs, _ms)),
                "prompt_eval_count_median": statistics.median(pe) if pe else None,
                "eval_count_median": statistics.median(ec) if ec else None,
                "n_missing_prefill": sum(1 for r in rs if r.get("prefill_tps") is None),
                "n_missing_decode": sum(1 for r in rs if r.get("decode_tps") is None),
                "n_not_length": sum(1 for r in rs if r.get("done_reason") != "length"),
                "output_short_share": sum(shorts) / len(shorts),
                "plausibility_median": statistics.median(plaus) if plaus else None,
            }
        )
    return {"rows": rows}


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _f(v: float | None, digits: int = 1) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def render_table(summary: dict[str, Any]) -> Table:
    t = Table(title="Geschwindigkeit (Median, IQR, CV)")
    for col in (
        "Modell",
        "Prompt",
        "Ausgabe",
        "n",
        "Prefill t/s",
        "Decode t/s",
        "TTFT ms",
        "CV Decode",
        "zu kurz",
        "fehlt P/D",
        "≠length",
        "Plausib.",
    ):
        t.add_column(col, justify="left" if col == "Modell" else "right")
    for r in summary["rows"]:
        p, d, tt = r["prefill_tps"], r["decode_tps"], r["ttft_ms"]
        t.add_row(
            r["model"],
            str(r["prompt_tokens"]),
            str(r["output_tokens"]),
            str(r["n"]),
            f"{_f(p['median'])} [{_f(p['q25'])}-{_f(p['q75'])}]",
            f"{_f(d['median'])} [{_f(d['q25'])}-{_f(d['q75'])}]",
            f"{_f(tt['median'], 0)} [{_f(tt['q25'], 0)}-{_f(tt['q75'], 0)}]",
            _f(d["cv"], 3),
            f"{r['output_short_share']:.0%}",
            f"{r.get('n_missing_prefill', '-')}/{r.get('n_missing_decode', '-')}",
            str(r.get("n_not_length", "-")),
            _f(r["plausibility_median"], 2),
        )
    return t
