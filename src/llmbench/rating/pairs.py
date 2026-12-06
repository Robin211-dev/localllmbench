"""Kandidatenpaare aus results.jsonl (gleiches Item + gleicher content_hash)."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmbench.rating.store import pair_key

EXCLUDED_AREAS = frozenset({"agentic", "tool_calling", "code"})


@dataclass(frozen=True)
class Candidate:
    pair_id: str
    run_ids: tuple[str, ...]
    item_id: str
    content_hash: str
    area: str
    prompt: str
    system: str | None
    model_a: str
    model_b: str
    answer_a: str
    answer_b: str


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def _pair_id(item_id: str, content_hash: str, a: str, b: str) -> str:
    key = "\x1f".join(pair_key(item_id, content_hash, a, b))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def build_candidates(
    run_dirs: Sequence[Path],
    *,
    areas: Iterable[str] | None = None,
    seed: int = 20261206,
    rated: set[tuple[str, str, str, str]] | None = None,
) -> list[Candidate]:
    """Alle ungeratenen Modellpaare je (item_id, content_hash), zufällig geordnet.

    Ohne ``areas`` entfallen Tool-Bereiche (agentic, tool_calling, code). Mit ``areas``
    werden genau diese Bereiche genommen. Leere Antworten zählen nicht.
    """
    wanted = None if areas is None else set(areas)
    done = rated or set()
    prompts: dict[str, tuple[str, str | None]] = {}
    # (item_id, hash) -> model -> (content, area, run_id)
    groups: dict[tuple[str, str], dict[str, tuple[str, str, str]]] = {}
    for d in run_dirs:
        run_id = d.name
        for it in _read_jsonl(d / "items.jsonl"):
            if isinstance(it.get("id"), str):
                prompts.setdefault(it["id"], (str(it.get("prompt", "")), it.get("system")))
        for rec in _read_jsonl(d / "results.jsonl"):
            if rec.get("phase") != "item":
                continue
            item_id, chash = rec.get("item_id"), rec.get("content_hash")
            model, content, area = rec.get("model"), rec.get("content"), rec.get("area")
            if not all(isinstance(x, str) for x in (item_id, chash, model, content, area)):
                continue
            assert isinstance(item_id, str) and isinstance(chash, str)
            assert isinstance(model, str) and isinstance(content, str) and isinstance(area, str)
            if not content.strip():
                continue
            if wanted is None:
                if area in EXCLUDED_AREAS:
                    continue
            elif area not in wanted:
                continue
            groups.setdefault((item_id, chash), {}).setdefault(model, (content, area, run_id))
    rng = random.Random(seed)
    out: list[Candidate] = []
    for (item_id, chash), by_model in sorted(groups.items()):
        for m1, m2 in itertools.combinations(sorted(by_model), 2):
            if pair_key(item_id, chash, m1, m2) in done:
                continue
            a, b = (m1, m2) if rng.random() < 0.5 else (m2, m1)
            prompt, system = prompts.get(item_id, ("(Prompt nicht verfügbar)", None))
            out.append(
                Candidate(
                    pair_id=_pair_id(item_id, chash, a, b),
                    run_ids=tuple(sorted({by_model[a][2], by_model[b][2]})),
                    item_id=item_id,
                    content_hash=chash,
                    area=by_model[a][1],
                    prompt=prompt,
                    system=system,
                    model_a=a,
                    model_b=b,
                    answer_a=by_model[a][0],
                    answer_b=by_model[b][0],
                )
            )
    rng.shuffle(out)
    return out
