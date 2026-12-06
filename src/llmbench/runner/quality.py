"""Qualitätslauf: Items je Modell senden, bewerten, jeden Datensatz sofort schreiben."""

from __future__ import annotations

import contextlib
import copy
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llmbench.agentic.codelab import score_episode
from llmbench.agentic.envs import make_env
from llmbench.agentic.loop import run_episode
from llmbench.agentic.textcalls import has_text_tool_call, tool_names
from llmbench.config import Preset
from llmbench.ollama.client import ChatResult, OllamaClient, OllamaError
from llmbench.perf.runner import preset_options
from llmbench.scorers.base import ModelOutput
from llmbench.tasks.base import Item

VERLAUF_MAX = 20_000
TEXT_CALL_DETAIL = "Tool-Aufruf als Text statt nativ (Formatfehler)"


def apply_text_call_rule(
    verdict: str,
    points: float,
    detail: str,
    *,
    content: str,
    tools: list[dict[str, Any]] | None,
    made_calls: bool,
    only_if_not_correct: bool = False,
) -> tuple[str, float, str]:
    """Text-Tool-Aufruf ohne nativen Aufruf wird zum Formatfehler (gemeinsam mit rescore)."""
    if only_if_not_correct and verdict == "correct":
        return verdict, points, detail
    if tools and not made_calls and has_text_tool_call(content, tool_names(tools)):
        return "format_error", 0.0, TEXT_CALL_DETAIL
    return verdict, points, detail


def _error_verdict(exc: OllamaError) -> str:
    """Modell ohne Tool-Unterstützung: eigener Status, kein Fehler des Laufs."""
    return "unsupported" if "does not support tools" in str(exc) else "error"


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
    if it.meta.get("agent"):
        return _run_agent_item(client, model, it, options, preset, base)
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
            "verdict": _error_verdict(exc),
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
        v, pts, det = apply_text_call_rule(
            s.verdict.value,
            s.points,
            s.detail,
            content=r.content,
            tools=it.tools,
            made_calls=bool(r.tool_calls),
        )
        rec.update(verdict=v, points=pts, detail=det)
    return rec


def _run_agent_item(
    client: OllamaClient,
    model: str,
    it: Item,
    options: dict[str, Any],
    preset: Preset,
    base: dict[str, Any],
) -> dict[str, Any]:
    """Agentik-Item: Episode in Mock-Umgebung, Bewertung über den Endzustand."""
    ag = it.meta["agent"]
    try:
        env = make_env(ag["env"], copy.deepcopy(ag["initial_state"]), ag.get("fail_once"))
        if ag["env"] != "codelab":
            _ = it.spec["expected"]  # Pflichtfeld prüfen
    except (KeyError, ValueError, TypeError) as exc:
        return {
            **base,
            "content": "",
            "thinking": "",
            "tool_calls": [],
            "verdict": "task_error",
            "points": 0.0,
            "detail": f"Ungültiges Agentik-Item: {exc}",
            "extracted": "",
            "done_reason": None,
            "truncated": False,
        }
    try:
        ep = run_episode(
            client, model, it, env, options, preset.think, max_steps=int(ag.get("max_steps", 8))
        )
    except OllamaError as exc:
        return {
            **base,
            "content": "",
            "thinking": "",
            "tool_calls": [],
            "verdict": _error_verdict(exc),
            "points": 0.0,
            "detail": str(exc),
            "extracted": "",
            "error": str(exc),
            "done_reason": None,
            "truncated": False,
        }
    verlauf = json.dumps(ep.messages, ensure_ascii=False)[:VERLAUF_MAX]
    s = score_episode(env, it)
    verdict, points, detail = s.verdict.value, s.points, s.detail
    verdict, points, detail = apply_text_call_rule(
        verdict,
        points,
        detail,
        content=ep.final_content,
        tools=env.tools(),
        made_calls=bool(ep.tool_calls_made),
        only_if_not_correct=True,
    )
    return {
        **base,
        "content": ep.final_content,
        "thinking": ep.total.thinking,
        "tool_calls": ep.tool_calls_made,
        **_timing(ep.total),
        "steps": ep.steps,
        "tool_calls_made": ep.tool_calls_made,
        "stopped_reason": ep.stopped_reason,
        "verlauf": verlauf,
        "verdict": verdict,
        "points": points,
        "detail": detail,
        "extracted": "",
    }
