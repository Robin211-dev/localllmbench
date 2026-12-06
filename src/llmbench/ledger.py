"""Append-only Ledger aller Läufe (JSON Lines)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from llmbench import paths

FIELDS = (
    "run_id",
    "attempt",
    "kind",
    "suite",
    "models",
    "status",
    "error",
    "started_utc",
    "finished_utc",
    "git_commit",
    "dir",
)


def append(entry: dict[str, Any], path: Path | None = None) -> None:
    p = path if path is not None else paths.LEDGER
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False, sort_keys=False)
    with p.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def count(path: Path | None = None) -> int:
    p = path if path is not None else paths.LEDGER
    if not p.is_file():
        return 0
    with p.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())
