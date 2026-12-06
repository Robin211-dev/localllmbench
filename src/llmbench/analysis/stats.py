"""Statistik der Auswertung (ADR-017): Wilson, Bootstrap, McNemar, Holm, Bradley-Terry."""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from llmbench.runner.summary import wilson

GRADED = ("correct", "wrong", "format_error")
_COUNTED = (*GRADED, "task_error", "error", "unsupported")
DEFAULT_SEED = 20261206
_NO_TOOLS = "does not support tools"


@dataclass(frozen=True)
class ItemResult:
    model: str
    item_id: str
    content_hash: str
    area: str
    verdict: str
    points: float

    @property
    def correct(self) -> bool:
        return self.verdict == "correct"

    @property
    def graded(self) -> bool:
        return self.verdict in GRADED


Results = dict[str, dict[tuple[str, str], ItemResult]]


def _verdict(rec: dict[str, Any]) -> str:
    verdict = str(rec.get("verdict", ""))
    if verdict == "error":
        # Kompatibilität für Altläufe: fehlende Tool-Unterstützung stand als "error" im Log.
        text = f"{rec.get('detail', '')} {rec.get('error', '')}"
        if _NO_TOOLS in text:
            return "unsupported"
    return verdict


def collect(records: Iterable[dict[str, Any]]) -> Results:
    """Letzter Datensatz je (Modell, item_id, content_hash) gewinnt; nur phase == "item"."""
    out: Results = {}
    for rec in records:
        if rec.get("phase") != "item":
            continue
        model = str(rec["model"])
        key = (str(rec["item_id"]), str(rec.get("content_hash", "")))
        out.setdefault(model, {})[key] = ItemResult(
            model=model,
            item_id=key[0],
            content_hash=key[1],
            area=str(rec.get("area", "")),
            verdict=_verdict(rec),
            points=float(rec.get("points") or 0.0),
        )
    return out


def comparable_areas(results: Results, models: Sequence[str]) -> list[str]:
    if not models:
        return []
    areas: set[str] = set()
    for m in models:
        areas.update(r.area for r in results.get(m, {}).values())
    keep = []
    for area in sorted(areas):
        ok = True
        for m in models:
            rows = [r for r in results.get(m, {}).values() if r.area == area]
            if not any(r.graded for r in rows) or any(r.verdict == "unsupported" for r in rows):
                ok = False
                break
        if ok:
            keep.append(area)
    return keep


def common_keys(
    results: Results, models: Sequence[str], areas: Sequence[str]
) -> list[tuple[str, str]]:
    if not models:
        return []
    sets = []
    for m in models:
        sets.append({k for k, r in results.get(m, {}).items() if r.area in areas and r.graded})
    return sorted(set.intersection(*sets))


def _percentile_ci(means: list[float], alpha: float) -> tuple[float, float]:
    means.sort()
    b = len(means)
    k = min(b - 1, int(alpha / 2 * b))
    lo, hi = means[k], means[b - 1 - k]
    return lo, hi


def bootstrap_mean_ci(
    values: Sequence[float], b: int = 2000, seed: int = DEFAULT_SEED, alpha: float = 0.05
) -> tuple[float, float, float] | None:
    """Perzentil-Bootstrap des Mittelwerts: (mean, lo, hi)."""
    n = len(values)
    if n == 0:
        return None
    mean = math.fsum(values) / n
    if n == 1:
        return (values[0], values[0], values[0])
    rng = random.Random(seed)
    means = [math.fsum(rng.choices(values, k=n)) / n for _ in range(b)]
    lo, hi = _percentile_ci(means, alpha)
    return mean, lo, hi


def mcnemar_exact(b01: int, b10: int) -> float:
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


@dataclass
class PairResult:
    a: str
    b: str
    n: int
    acc_a: float
    acc_b: float
    diff_points: float
    diff_lo: float
    diff_hi: float
    b01: int
    b10: int
    p: float
    p_holm: float
    distinguishable: bool


def paired_compare(
    results: Results,
    a: str,
    b: str,
    keys: Sequence[tuple[str, str]],
    b_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> PairResult:
    ra = [results[a][k] for k in keys]
    rb = [results[b][k] for k in keys]
    n = len(keys)
    b01 = sum(1 for x, y in zip(ra, rb, strict=True) if x.correct and not y.correct)
    b10 = sum(1 for x, y in zip(ra, rb, strict=True) if y.correct and not x.correct)
    p = mcnemar_exact(b01, b10)
    diffs = [x.points - y.points for x, y in zip(ra, rb, strict=True)]
    ci = bootstrap_mean_ci(diffs, b=b_boot, seed=seed)
    mean, lo, hi = ci if ci else (0.0, 0.0, 0.0)
    return PairResult(
        a=a,
        b=b,
        n=n,
        acc_a=sum(x.correct for x in ra) / n if n else 0.0,
        acc_b=sum(y.correct for y in rb) / n if n else 0.0,
        diff_points=mean,
        diff_lo=lo,
        diff_hi=hi,
        b01=b01,
        b10=b10,
        p=p,
        p_holm=p,
        distinguishable=p < 0.05,
    )


@dataclass
class BTEntry:
    model: str
    strength: float
    lo: float
    hi: float
    group: int


def _bt_fit(wins: list[list[float]], tol: float = 1e-9, max_iter: int = 10_000) -> list[float]:
    """MM-Algorithmus (Hunter 2004); liefert zentrierte log-Stärken."""
    m = len(wins)
    p = [1.0] * m
    total_wins = [sum(row) for row in wins]
    for _ in range(max_iter):
        new = []
        for i in range(m):
            denom = 0.0
            for j in range(m):
                if i != j:
                    denom += (wins[i][j] + wins[j][i]) / (p[i] + p[j])
            new.append(total_wins[i] / denom if denom > 0 else p[i])
        gm = math.exp(statistics.fmean(math.log(x) for x in new))
        new = [x / gm for x in new]
        delta = max(abs(x - y) for x, y in zip(new, p, strict=True))
        p = new
        if delta < tol:
            break
    logs = [math.log(x) for x in p]
    centre = statistics.fmean(logs)
    return [x - centre for x in logs]


def _bt_wins(patterns: Counter[tuple[bool, ...]], m: int) -> list[list[float]]:
    wins = [[0.5 if i != j else 0.0 for j in range(m)] for i in range(m)]
    for pat, cnt in patterns.items():
        for i in range(m):
            if not pat[i]:
                continue
            for j in range(m):
                if i != j and not pat[j]:
                    wins[i][j] += cnt
    return wins


def bradley_terry(
    results: Results,
    models: Sequence[str],
    keys: Sequence[tuple[str, str]],
    b_boot: int = 1000,
    seed: int = DEFAULT_SEED,
) -> list[BTEntry]:
    m = len(models)
    if m == 0:
        return []
    if m == 1:
        return [BTEntry(models[0], 0.0, 0.0, 0.0, 1)]
    rows = [tuple(results[mod][k].correct for mod in models) for k in keys]
    point = _bt_fit(_bt_wins(Counter(rows), m))
    samples: list[list[float]] = [[] for _ in range(m)]
    rng = random.Random(seed)
    if rows:
        for _ in range(b_boot):
            fit = _bt_fit(_bt_wins(Counter(rng.choices(rows, k=len(rows))), m))
            for i in range(m):
                samples[i].append(fit[i])
    entries = []
    for i, mod in enumerate(models):
        lo, hi = _percentile_ci(samples[i], 0.05) if samples[i] else (point[i], point[i])
        entries.append(BTEntry(mod, point[i], lo, hi, 0))
    entries.sort(key=lambda e: (-e.strength, e.model))
    group = 1
    start = entries[0]
    for e in entries:
        if e.hi < start.lo:
            group += 1
            start = e
        e.group = group
    return entries


def _area_stats(rows: list[ItemResult], seed: int) -> dict[str, Any]:
    counts = {v: sum(1 for r in rows if r.verdict == v) for v in _COUNTED}
    graded = [r for r in rows if r.graded]
    g = len(graded)
    ci = wilson(counts["correct"], g)
    mp = bootstrap_mean_ci([r.points for r in graded], seed=seed)
    return {
        "n": len(rows),
        **counts,
        "accuracy": counts["correct"] / g if g else None,
        "ci_low": ci[0] if ci else None,
        "ci_high": ci[1] if ci else None,
        "mean_points": mp[0] if mp else None,
        "mp_low": mp[1] if mp else None,
        "mp_high": mp[2] if mp else None,
        "explorative": g < 50,
        "format_error_share": counts["format_error"] / g if g else None,
    }


def analyze(
    records: Iterable[dict[str, Any]],
    models: list[str] | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    results = collect(records)
    mods = sorted(results) if models is None else list(models)
    for m in mods:
        results.setdefault(m, {})
    notes: list[str] = []

    areas: dict[str, dict[str, Any]] = {}
    all_areas = sorted({r.area for m in mods for r in results[m].values()})
    for area in all_areas:
        areas[area] = {
            m: _area_stats([r for r in results[m].values() if r.area == area], seed) for m in mods
        }

    comp = comparable_areas(results, mods)
    keys = common_keys(results, mods, comp)
    for m in mods:
        missing = sorted({r.area for r in results[m].values() if r.verdict == "unsupported"})
        if missing:
            notes.append(
                f"{m}: Bereiche ohne Tool-Unterstützung: {', '.join(missing)}"
                " – nicht im gemeinsamen Gesamtwert"
            )
    if len(keys) < 50:
        notes.append("Weniger als 50 gemeinsame Items: explorativ")
    if not comp:
        notes.append("Keine vergleichbaren Bereiche für diese Modellauswahl")

    per_model: dict[str, Any] = {}
    for m in mods:
        rows = [results[m][k] for k in keys]
        st = _area_stats(rows, seed)
        per_model[m] = {
            k: st[k] for k in ("accuracy", "ci_low", "ci_high", "mean_points", "mp_low", "mp_high")
        }

    pairs = [
        paired_compare(results, a, b, keys, seed=seed) for a, b in itertools.combinations(mods, 2)
    ]
    adj = holm([p.p for p in pairs])
    for pr, ph in zip(pairs, adj, strict=True):
        pr.p_holm = ph
        pr.distinguishable = ph < 0.05
    ranking = bradley_terry(results, mods, keys, seed=seed)

    return {
        "models": mods,
        "areas": areas,
        "comparable_areas": comp,
        "common": {"n_items": len(keys), "per_model": per_model},
        "pairs": [asdict(p) for p in pairs],
        "ranking": [asdict(e) for e in ranking],
        "notes": notes,
    }
