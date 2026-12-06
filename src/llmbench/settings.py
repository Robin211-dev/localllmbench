"""Laufzeiteinstellungen (nur 127.0.0.1 erlaubt)."""

from __future__ import annotations

import os

ALLOWED_HOST = "127.0.0.1"
OLLAMA_HOST = ALLOWED_HOST
DEFAULT_PORT = 11500
MODEL_BUDGET_BYTES = 10 * 10**9


def validate_host(host: str) -> str:
    if host != ALLOWED_HOST:
        raise ValueError(f"Nur {ALLOWED_HOST} ist erlaubt, nicht {host!r}")
    return host


def get_port() -> int:
    raw = os.environ.get("LLMBENCH_PORT")
    if raw is None or raw == "":
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValueError(f"LLMBENCH_PORT ungültig: {raw!r}") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"LLMBENCH_PORT außerhalb 1-65535: {port}")
    return port


def base_url(host: str = OLLAMA_HOST, port: int | None = None) -> str:
    validate_host(host)
    return f"http://{host}:{port if port is not None else get_port()}"
