"""Erkennung von Tool-Aufrufen, die als Text statt nativ ausgegeben wurden.

Manche Modelle (bzw. ihre Ollama-Vorlagen) schreiben den Aufruf als JSON in den
Antworttext, statt ihn als `tool_calls` zu liefern. Das ist ein Formatfehler
(nicht „falsch“): der Aufruf erreicht das Werkzeug nie. Gezählt, nie repariert.
"""

from __future__ import annotations

import json
from typing import Any

_DECODER = json.JSONDecoder()


def tool_names(tools: list[dict[str, Any]] | None) -> set[str]:
    names: set[str] = set()
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.add(fn["name"])
    return names


def has_text_tool_call(content: str, names: set[str]) -> bool:
    """True bei einem JSON-Objekt {"name": <Tool>, "arguments"/"parameters": …} im Text."""
    if not content or not names:
        return False
    i = content.find("{")
    while i != -1:
        try:
            obj, end = _DECODER.raw_decode(content, i)
        except json.JSONDecodeError:
            i = content.find("{", i + 1)
            continue
        if _is_call(obj, names):
            return True
        i = content.find("{", end if end > i else i + 1)
    return False


def _is_call(obj: Any, names: set[str]) -> bool:
    if not isinstance(obj, dict):
        return False
    if isinstance(obj.get("function"), dict):
        obj = obj["function"]
    return obj.get("name") in names and ("arguments" in obj or "parameters" in obj)
