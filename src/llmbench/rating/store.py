"""Append-only Speicher für Stimmen (ratings/ratings.jsonl)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VOTES = ("a", "b", "tie", "skip")


def pair_key(
    item_id: str, content_hash: str, model_x: str, model_y: str
) -> tuple[str, str, str, str]:
    """Reihenfolgeunabhängiger Schlüssel eines Paares."""
    lo, hi = sorted((model_x, model_y))
    return (item_id, content_hash, lo, hi)


@dataclass
class LoadResult:
    records: list[dict[str, Any]]
    broken: int


class RatingStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        if record.get("vote") not in VOTES:
            raise ValueError(f"Ungültige Stimme: {record.get('vote')!r}")
        rec = {"ts_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), **record}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def load(self) -> LoadResult:
        """Liest alle gültigen Zeilen; kaputte Zeilen werden gezählt, nicht abgebrochen."""
        records: list[dict[str, Any]] = []
        broken = 0
        if not self.path.is_file():
            return LoadResult(records, 0)
        with self.path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    broken += 1
                    continue
                if (
                    not isinstance(rec, dict)
                    or rec.get("vote") not in VOTES
                    or not all(
                        isinstance(rec.get(k), str)
                        for k in ("item_id", "content_hash", "model_a", "model_b")
                    )
                ):
                    broken += 1
                    continue
                records.append(rec)
        return LoadResult(records, broken)

    def rated_keys(self) -> set[tuple[str, str, str, str]]:
        return {
            pair_key(r["item_id"], r["content_hash"], r["model_a"], r["model_b"])
            for r in self.load().records
        }
