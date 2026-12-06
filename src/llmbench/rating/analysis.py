"""Auswertung menschlicher Stimmen: Zählung und Bradley-Terry (getrennt von Maschinenscores)."""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Any

from llmbench.analysis.stats import DEFAULT_SEED, _bt_fit, _percentile_ci

MIN_VOTES = 50


def _wins_matrix(votes: list[tuple[int, int, str]], m: int) -> list[list[float]]:
    # Prior 0,5 je Paar wie in stats._bt_wins (hält die Schätzung endlich)
    w = [[0.5 if i != j else 0.0 for j in range(m)] for i in range(m)]
    for a, b, v in votes:
        if v == "a":
            w[a][b] += 1.0
        elif v == "b":
            w[b][a] += 1.0
        else:
            w[a][b] += 0.5
            w[b][a] += 0.5
    return w


def analyze_ratings(
    records: Iterable[dict[str, Any]], b_boot: int = 500, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    recs = list(records)
    skipped = sum(1 for r in recs if r.get("vote") == "skip")
    valid = [
        r
        for r in recs
        if r.get("vote") in ("a", "b", "tie")
        and isinstance(r.get("model_a"), str)
        and isinstance(r.get("model_b"), str)
    ]
    models = sorted({r["model_a"] for r in valid} | {r["model_b"] for r in valid})
    idx = {m: i for i, m in enumerate(models)}
    stats = {m: {"model": m, "wins": 0, "losses": 0, "ties": 0, "n": 0} for m in models}
    votes: list[tuple[int, int, str]] = []
    for r in valid:
        a, b, v = r["model_a"], r["model_b"], r["vote"]
        votes.append((idx[a], idx[b], v))
        stats[a]["n"] += 1
        stats[b]["n"] += 1
        if v == "tie":
            stats[a]["ties"] += 1
            stats[b]["ties"] += 1
        else:
            win, lose = (a, b) if v == "a" else (b, a)
            stats[win]["wins"] += 1
            stats[lose]["losses"] += 1

    n = len(votes)
    notes: list[str] = []
    if n < MIN_VOTES:
        notes.append(f"Weniger als {MIN_VOTES} Stimmen ({n}): explorativ")
    ranking: list[dict[str, Any]] = []
    m = len(models)
    if m >= 2:
        point = _bt_fit(_wins_matrix(votes, m))
        rng = random.Random(seed)
        samples: list[list[float]] = [[] for _ in range(m)]
        for _ in range(b_boot):
            fit = _bt_fit(_wins_matrix(rng.choices(votes, k=n), m))
            for i in range(m):
                samples[i].append(fit[i])
        for i, mod in enumerate(models):
            lo, hi = _percentile_ci(samples[i], 0.05)
            ranking.append({"model": mod, "strength": point[i], "lo": lo, "hi": hi, "group": 0})
    elif m == 1:
        ranking.append({"model": models[0], "strength": 0.0, "lo": 0.0, "hi": 0.0, "group": 1})
    ranking.sort(key=lambda e: (-e["strength"], e["model"]))
    if ranking:
        group = 1
        start = ranking[0]
        for e in ranking:
            if e["hi"] < start["lo"]:
                group += 1
                start = e
            e["group"] = group
    return {
        "n_votes": n,
        "n_skipped": skipped,
        "explorative": n < MIN_VOTES,
        "per_model": [stats[mod] for mod in models],
        "ranking": ranking,
        "notes": notes,
    }
