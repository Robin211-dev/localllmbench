"""Schlanker Ollama-Client (native API, Streaming, Wanduhr- und Server-Zeiten getrennt)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel

from llmbench import settings


class OllamaError(Exception):
    """HTTP- oder API-Fehler von Ollama."""


class PsEntry(BaseModel):
    name: str
    digest: str | None = None
    size: int | None = None
    size_vram: int | None = None


class ShowInfo(BaseModel):
    family: str | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None
    format: str | None = None


def _int(d: dict[str, Any], key: str) -> int | None:
    v = d.get(key)
    return int(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def _tps(count: int | None, dur_ns: int | None) -> float | None:
    if count is None or dur_ns is None or dur_ns <= 0:
        return None
    return count / (dur_ns / 1e9)


@dataclass(frozen=True)
class ChatResult:
    content: str
    thinking: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    done_reason: str | None = None
    total_duration_ns: int | None = None
    load_duration_ns: int | None = None
    prompt_eval_count: int | None = None
    prompt_eval_duration_ns: int | None = None
    eval_count: int | None = None
    eval_duration_ns: int | None = None
    wall_total_ns: int = 0
    ttft_wall_ns: int | None = None

    @property
    def prefill_tps(self) -> float | None:
        return _tps(self.prompt_eval_count, self.prompt_eval_duration_ns)

    @property
    def decode_tps(self) -> float | None:
        return _tps(self.eval_count, self.eval_duration_ns)


class OllamaClient:
    def __init__(
        self,
        base_url: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 600,
    ) -> None:
        self.base_url = base_url if base_url is not None else settings.base_url()
        self._http = httpx.Client(
            base_url=self.base_url, transport=transport, timeout=timeout, trust_env=False
        )

    def close(self) -> None:
        self._http.close()

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        try:
            r = self._http.request(method, path, json=body)
        except httpx.HTTPError as exc:
            raise OllamaError(f"{method} {path}: {exc}") from exc
        if r.status_code >= 400:
            raise OllamaError(f"{method} {path}: HTTP {r.status_code}: {r.text[:300]}")
        try:
            return r.json()
        except ValueError as exc:
            raise OllamaError(f"{method} {path}: keine gültige JSON-Antwort") from exc

    def version(self) -> str:
        return str(self._request("GET", "/api/version").get("version", ""))

    def ps(self) -> list[PsEntry]:
        data = self._request("GET", "/api/ps")
        return [
            PsEntry(
                name=str(m.get("name") or m.get("model") or ""),
                digest=m.get("digest"),
                size=_int(m, "size"),
                size_vram=_int(m, "size_vram"),
            )
            for m in data.get("models") or []
        ]

    def show(self, model: str) -> ShowInfo:
        data = self._request("POST", "/api/show", {"model": model})
        d = data.get("details") or {}
        return ShowInfo(
            family=d.get("family"),
            parameter_size=d.get("parameter_size"),
            quantization_level=d.get("quantization_level"),
            format=d.get("format"),
        )

    def unload(self, model: str) -> None:
        self._request("POST", "/api/chat", {"model": model, "messages": [], "keep_alive": 0})

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        options: dict[str, Any],
        think: bool | None,
        keep_alive: str | int | None = "5m",
        tools: list[dict[str, Any]] | None = None,
        clock: Callable[[], int] = time.perf_counter_ns,
    ) -> ChatResult:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": options,
        }
        if think is not None:
            body["think"] = think
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        if tools:
            body["tools"] = tools
        content: list[str] = []
        thinking: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        final: dict[str, Any] = {}
        t_first: int | None = None
        t_send = clock()
        try:
            with self._http.stream("POST", "/api/chat", json=body) as r:
                if r.status_code >= 400:
                    r.read()
                    raise OllamaError(f"POST /api/chat: HTTP {r.status_code}: {r.text[:300]}")
                for line in r.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError as exc:
                        raise OllamaError(f"Ungültige Stream-Zeile: {line[:200]!r}") from exc
                    if obj.get("error"):
                        raise OllamaError(f"Ollama-Fehler: {obj['error']}")
                    msg = obj.get("message") or {}
                    c = msg.get("content") or ""
                    th = msg.get("thinking") or ""
                    if (c or th) and t_first is None:
                        t_first = clock()
                    content.append(c)
                    thinking.append(th)
                    tool_calls.extend(msg.get("tool_calls") or [])
                    if obj.get("done"):
                        final = obj
                        break
        except httpx.HTTPError as exc:
            raise OllamaError(f"POST /api/chat: {exc}") from exc
        t_done = clock()
        return ChatResult(
            content="".join(content),
            thinking="".join(thinking),
            tool_calls=tool_calls,
            done_reason=final.get("done_reason"),
            total_duration_ns=_int(final, "total_duration"),
            load_duration_ns=_int(final, "load_duration"),
            prompt_eval_count=_int(final, "prompt_eval_count"),
            prompt_eval_duration_ns=_int(final, "prompt_eval_duration"),
            eval_count=_int(final, "eval_count"),
            eval_duration_ns=_int(final, "eval_duration"),
            wall_total_ns=t_done - t_send,
            ttft_wall_ns=None if t_first is None else t_first - t_send,
        )
