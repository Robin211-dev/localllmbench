"""Episoden-Schleife: Modell ruft Tools der Mock-Umgebung, bis es ohne Tool-Aufruf antwortet."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any

from llmbench.agentic.envs import Env
from llmbench.ollama.client import ChatResult
from llmbench.tasks.base import Item


@dataclass
class Episode:
    messages: list[dict[str, Any]]
    tool_calls_made: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    final_content: str = ""
    stopped_reason: str = "final"  # "final" | "max_steps"
    total: ChatResult = field(default_factory=lambda: ChatResult(content="", thinking=""))


def _add(a: int | None, b: int | None) -> int | None:
    if a is None and b is None:
        return None
    return (a or 0) + (b or 0)


def _accumulate(total: ChatResult, r: ChatResult, first: bool) -> ChatResult:
    """Zeitfelder summieren; Prefill/Decode bleiben getrennt, Ladezeit eigenes Feld."""
    return dataclasses.replace(
        total,
        total_duration_ns=_add(total.total_duration_ns, r.total_duration_ns),
        load_duration_ns=_add(total.load_duration_ns, r.load_duration_ns),
        prompt_eval_count=_add(total.prompt_eval_count, r.prompt_eval_count),
        prompt_eval_duration_ns=_add(total.prompt_eval_duration_ns, r.prompt_eval_duration_ns),
        eval_count=_add(total.eval_count, r.eval_count),
        eval_duration_ns=_add(total.eval_duration_ns, r.eval_duration_ns),
        wall_total_ns=total.wall_total_ns + r.wall_total_ns,
        ttft_wall_ns=r.ttft_wall_ns if first else total.ttft_wall_ns,
        done_reason=r.done_reason,
        thinking=total.thinking + r.thinking,
    )


def _parse_args(raw: Any) -> tuple[Any, str | None]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            return {}, f"Argumente sind kein gültiges JSON ({exc.msg})"
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        return {}, "Argumente müssen ein Objekt sein"
    return raw, None


def run_episode(
    client: Any,
    model: str,
    item: Item,
    env: Env,
    options: dict[str, Any],
    think: bool | None,
    max_steps: int = 8,
) -> Episode:
    messages: list[dict[str, Any]] = []
    if item.system:
        messages.append({"role": "system", "content": item.system})
    messages.append({"role": "user", "content": item.prompt})
    ep = Episode(messages=messages)
    tools = env.tools()
    for _ in range(max_steps):
        r: ChatResult = client.chat(model, messages, options=options, think=think, tools=tools)
        ep.total = _accumulate(ep.total, r, first=ep.steps == 0)
        ep.steps += 1
        if not r.tool_calls:
            messages.append({"role": "assistant", "content": r.content})
            ep.final_content = r.content
            ep.total = dataclasses.replace(ep.total, content=r.content)
            return ep
        parsed: list[tuple[str, dict[str, Any], str | None]] = []
        for tc in r.tool_calls:
            fn = tc.get("function") or {}
            args, err = _parse_args(fn.get("arguments"))
            parsed.append((str(fn.get("name", "")), args, err))
        messages.append(
            {
                "role": "assistant",
                "content": r.content,
                "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a, _ in parsed],
            }
        )
        for name, args, err in parsed:
            result = (
                json.dumps({"fehler": err}, ensure_ascii=False) if err else env.call(name, args)
            )
            ep.tool_calls_made.append({"name": name, "arguments": args, "result": result})
            messages.append({"role": "tool", "content": result, "tool_name": name})
        ep.final_content = r.content
        ep.total = dataclasses.replace(ep.total, content=r.content)
    ep.stopped_reason = "max_steps"
    return ep
