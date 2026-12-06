"""Referenzprüfung für Agentik-Items: Referenzabfolge auf frischer Umgebung ausführen."""

from __future__ import annotations

import copy
from typing import Any

from llmbench.agentic.codelab import check_codelab_reference, score_episode
from llmbench.agentic.envs import Env, make_env
from llmbench.scorers.base import Score, Verdict
from llmbench.tasks.base import Item


def fresh_env(item: Item) -> Env:
    ag = item.meta["agent"]
    return make_env(ag["env"], copy.deepcopy(ag["initial_state"]), ag.get("fail_once"))


def run_calls(item: Item, calls: list[dict[str, Any]]) -> Score:
    """Führt Tool-Aufrufe (Ollama-Format) auf frischer Umgebung aus und bewertet den Endzustand."""
    env = fresh_env(item)
    for c in calls:
        fn = c["function"]
        env.call(fn["name"], fn["arguments"])
    return score_episode(env, item)


def check_agentic_reference(item: Item) -> Score:
    """Referenz -> correct; Referenz ohne letzten Schritt -> nicht correct."""
    s = run_calls(item, item.reference_tool_calls)
    if s.verdict is not Verdict.CORRECT:
        raise AssertionError(f"{item.id}: Referenzabfolge nicht korrekt: {s.detail}")
    p = run_calls(item, item.reference_tool_calls[:-1])
    if p.verdict is Verdict.CORRECT:
        raise AssertionError(f"{item.id}: perturbierte Abfolge (ohne letzten Schritt) korrekt")
    if item.meta["agent"].get("env") == "codelab":
        check_codelab_reference(item)
    return s
