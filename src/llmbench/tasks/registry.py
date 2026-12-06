"""Aufgaben-Registry: handgeschriebene Items (tasks/<area>/*.jsonl) + Generatoren."""

from __future__ import annotations

import importlib
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import cast

from llmbench import paths
from llmbench.config import Suite
from llmbench.tasks.base import AREAS, Item

DEFAULT_N = 50
GEN_PACKAGE = "llmbench.tasks.gen"


def _tasks_dir() -> Path:
    return paths.ROOT / "tasks"


def _generator(area: str) -> Callable[[int, int], list[Item]] | None:
    name = f"{GEN_PACKAGE}.{area}"
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name in (name, GEN_PACKAGE):
            return None
        raise
    fn = getattr(mod, "generate", None)
    if fn is None:
        return None
    return cast("Callable[[int, int], list[Item]]", fn)


def load_handwritten(area: str) -> list[Item]:
    """Alle Items aus tasks/<area>/ (sortierte jsonl-Dateien); fehlt das Verzeichnis: keine."""
    d = _tasks_dir() / area
    items: list[Item] = []
    if not d.is_dir():
        return items
    for f in sorted(d.glob("*.jsonl")):
        with f.open(encoding="utf-8") as fh:
            for no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    items.append(Item.from_dict(json.loads(line)))
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{f.name}:{no}: ungültiges Item ({exc})") from exc
    return items


def validate_items(items: list[Item], area: str) -> None:
    ids: set[str] = set()
    hashes: dict[str, str] = {}
    for it in items:
        if it.area != area:
            raise ValueError(f"{it.id}: Bereich {it.area!r} statt {area!r}")
        if it.id in ids:
            raise ValueError(f"Doppelte Item-ID: {it.id}")
        ids.add(it.id)
        h = it.content_hash()
        if h in hashes:
            raise ValueError(f"Doppelter content_hash {h}: {hashes[h]} und {it.id}")
        hashes[h] = it.id


def available_areas() -> list[str]:
    found: list[str] = []
    for area in AREAS:
        d = _tasks_dir() / area
        has_files = d.is_dir() and any(d.glob("*.jsonl"))
        if has_files or _generator(area) is not None:
            found.append(area)
    return found


def load_area(area: str, seed: int, n: int | None) -> list[Item]:
    if area not in AREAS:
        raise ValueError(f"Unbekannter Bereich: {area}")
    hand = load_handwritten(area)
    validate_items(hand, area)
    gen = _generator(area)
    if n is None:
        items = list(hand)
        if gen is not None:
            items += gen(seed, DEFAULT_N)
    elif len(hand) >= n:
        idx = sorted(random.Random(seed).sample(range(len(hand)), n))
        items = [hand[i] for i in idx]
    else:
        items = list(hand)
        rest = n - len(hand)
        if gen is not None:
            items += gen(seed, rest)[:rest]
    validate_items(items, area)
    return items


def load_suite(
    suite_cfg: Suite, seed: int | None = None, areas: list[str] | None = None
) -> list[Item]:
    s = suite_cfg.seed if seed is None else seed
    wanted = suite_cfg.areas if areas is None else [a for a in suite_cfg.areas if a in areas]
    items: list[Item] = []
    for area in wanted:
        items += load_area(area, s, suite_cfg.items_per_area)
    return items
