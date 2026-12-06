"""Qualitätslauf: Items je Modell senden, bewerten, jeden Datensatz sofort schreiben."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llmbench.config import Preset
from llmbench.ollama.client import ChatResult, OllamaClient, OllamaError
from llmbench.perf.runner import preset_options
from llmbench.scorers.base import ModelOutput
from llmbench.tasks.base import Item

WARMUP_PROMPT = "Nenne kurz drei deutsche Städte."
RESULTS_FILE = "results.jsonl"


def quality_options(preset: Preset) -> dict[str, Any]:
    """Tatsächlich gesendete Optionen (explizit, unabhängig von Modelfile-Defaults)."""
    return {
        **preset_options(preset),
        "num_ctx": preset.num_ctx,
        "num_predict": preset.num_predict,
    }


def _timing(r: ChatResult) -> dict[str, Any]:
    return {
        "done_reason": r.done_reason,
        "truncated": r.done_reason == "length",
        "total_duration_ns": r.total_duration_ns,
        "load_duration_ns": r.load_duration_ns,
        "prompt_eval_count": r.prompt_eval_count,
        "prompt_eval_duration_ns": r.prompt_eval_duration_ns,
        "eval_count": r.eval_count,
        "eval_duration_ns": r.eval_duration_ns,
        "wall_total_ns": r.wall_total_ns,
        "ttft_wall_ns": r.ttft_wall_ns,
        "prefill_tps": r.prefill_tps,
        "decode_tps": r.decode_tps,
    }


def load_results(path: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    if not path.is_file():
        return recs
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs


def load_done(path: Path) -> set[tuple[str, str]]:
    """Fertige (Modell, Item-ID)-Paare; "error"-Datensätze werden beim Fortsetzen wiederholt."""
    return {
        (r["model"], r["item_id"])
        for r in load_results(path)
        if r.get("phase") == "item" and r.get("verdict") != "error"
    }


def run_quality(
    client: OllamaClient,
    models: list[str],
    items: list[Item],
    preset: Preset,
    out_dir: Path,
    on_result: Callable[[dict[str, Any]], None] | None = None,
    done: set[tuple[str, str]] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    options = quality_options(preset)
    skip = done or set()

    with (out_dir / RESULTS_FILE).open("a", encoding="utf-8") as fh:

        def emit(rec: dict[str, Any]) -> None:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            if on_result is not None:
                on_result(rec)

        for model in models:
            todo = [it for it in items if (model, it.id) not in skip]
            if not todo:
                continue
            client.unload(model)
            try:
                w = client.chat(
                    model,
                    [{"role": "user", "content": WARMUP_PROMPT}],
                    options=options,
                    think=preset.think,
                )
                emit({"model": model, "phase": "warmup", **_timing(w)})
                for it in todo:
                    emit(_run_item(client, model, it, options, preset))
            finally:
                with contextlib.suppress(OllamaError):
                    client.unload(model)


def _run_item(
    client: OllamaClient, model: str, it: Item, options: dict[str, Any], preset: Preset
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "model": model,
        "phase": "item",
        "item_id": it.id,
        "area": it.area,
        "subtype": it.subtype,
        "content_hash": it.content_hash(),
    }
    messages: list[dict[str, Any]] = []
    if it.system:
        messages.append({"role": "system", "content": it.system})
    messages.append({"role": "user", "content": it.prompt})
    try:
        r = client.chat(model, messages, options=options, think=preset.think, tools=it.tools)
    except OllamaError as exc:
        return {
            **base,
            "content": "",
            "thinking": "",
            "tool_calls": [],
            "verdict": "error",
            "points": 0.0,
            "detail": str(exc),
            "extracted": "",
            "error": str(exc),
            "done_reason": None,
            "truncated": False,
        }
    rec: dict[str, Any] = {
        **base,
        "content": r.content,
        "thinking": r.thinking,
        "tool_calls": r.tool_calls,
        **_timing(r),
    }
    try:
        s = it.score(ModelOutput(r.content, r.thinking, list(r.tool_calls)))
    except ValueError as exc:  # Fehler der Aufgabe, nicht des Modells
        rec.update(verdict="task_error", points=0.0, detail=str(exc), extracted="")
    else:
        rec.update(
            verdict=s.verdict.value,
            points=s.points,
            detail=s.detail,
            extracted="" if s.extracted is None else str(s.extracted),
        )
    return rec
