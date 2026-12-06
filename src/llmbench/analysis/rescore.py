"""Neubewertung gespeicherter Läufe in-memory (Rohdaten bleiben unverändert, ADR-017)."""

from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llmbench.agentic.envs import make_env
from llmbench.runner.quality import apply_text_call_rule
from llmbench.scorers.base import ModelOutput
from llmbench.scorers.end_state import score_state
from llmbench.tasks.base import Item

ITEMS_FILE = "items.jsonl"
RESULTS_FILE = "results.jsonl"


@dataclass
class RescoreStats:
    total: int = 0
    changed: int = 0
    skipped: int = 0
    transitions: dict[str, int] = field(default_factory=dict)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def _agent_verdict(item: Item, rec: dict[str, Any]) -> tuple[str, float, str, str]:
    ag = item.meta["agent"]
    env = make_env(ag["env"], copy.deepcopy(ag["initial_state"]), ag.get("fail_once"))
    calls = rec.get("tool_calls_made") or []
    for c in calls:
        env.call(c.get("name", ""), c.get("arguments"))
    s = score_state(env.state, item.spec["expected"])
    v, pts, det = apply_text_call_rule(
        s.verdict.value,
        s.points,
        s.detail,
        content=rec.get("content") or "",
        tools=env.tools(),
        made_calls=bool(calls),
        only_if_not_correct=True,
    )
    return v, pts, det, ""


def _plain_verdict(item: Item, rec: dict[str, Any]) -> tuple[str, float, str, str]:
    calls = list(rec.get("tool_calls") or [])
    content = rec.get("content") or ""
    try:
        s = item.score(ModelOutput(content, rec.get("thinking") or "", calls))
    except ValueError as exc:
        return "task_error", 0.0, str(exc), ""
    v, pts, det = apply_text_call_rule(
        s.verdict.value,
        s.points,
        s.detail,
        content=content,
        tools=item.tools,
        made_calls=bool(calls),
    )
    return v, pts, det, "" if s.extracted is None else str(s.extracted)


def _rescore_one(item: Item, rec: dict[str, Any]) -> dict[str, Any]:
    old = rec.get("verdict")
    if old == "error" and "does not support tools" in str(rec.get("detail", "")):
        v, pts, det, ext = "unsupported", 0.0, rec.get("detail", ""), rec.get("extracted", "")
    elif old in ("error", "task_error"):
        v, pts, det, ext = (
            old,
            rec.get("points", 0.0),
            rec.get("detail", ""),
            rec.get("extracted", ""),
        )
    elif item.meta.get("agent"):
        try:
            v, pts, det, ext = _agent_verdict(item, rec)
        except (KeyError, ValueError, TypeError) as exc:
            v, pts, det, ext = "task_error", 0.0, f"Ungültiges Agentik-Item: {exc}", ""
    else:
        v, pts, det, ext = _plain_verdict(item, rec)
    out = copy.deepcopy(rec)
    out.update(verdict=v, points=pts, detail=det, extracted=ext, orig_verdict=old, rescored=True)
    return out


def rescore_records(
    items: dict[str, Item], records: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], RescoreStats]:
    stats = RescoreStats()
    trans: Counter[str] = Counter()
    out: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("phase") != "item":
            out.append(copy.deepcopy(rec))
            continue
        stats.total += 1
        item = items.get(rec.get("item_id", ""))
        if item is None or item.content_hash() != rec.get("content_hash"):
            stats.skipped += 1
            out.append(copy.deepcopy(rec))
            continue
        new = _rescore_one(item, rec)
        if new["verdict"] != new["orig_verdict"]:
            stats.changed += 1
            trans[f"{new['orig_verdict']}→{new['verdict']}"] += 1
        out.append(new)
    stats.transitions = dict(trans)
    return out, stats


def rescore_run(run_dir: Path) -> tuple[list[dict[str, Any]], RescoreStats]:
    items = {d["id"]: Item.from_dict(d) for d in _read_jsonl(run_dir / ITEMS_FILE)}
    return rescore_records(items, _read_jsonl(run_dir / RESULTS_FILE))
