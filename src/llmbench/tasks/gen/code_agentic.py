"""Generator code_agentic: Code-Mehrschritt mit der Umgebung CodeLab (ADR-018 §2).

Auswahl: 10 feste Items aus tasks/code/implement.jsonl (nur Items mit mindestens 4 Testfunktionen),
deterministisch per Seed. Der Prompt ist die ursprüngliche Aufgabe plus Werkzeughinweis. Bewertung
der Abgabe gegen alle Tests (Runner: `score_episode`), Scorer-Feld `unit_tests` mit denselben
tests/entrypoint wie das Ursprungsitem.
"""

from __future__ import annotations

import json
import random
from typing import Any

from llmbench import paths
from llmbench.agentic.codelab import CodeLab, count_tests
from llmbench.scorers.unit_tests import extract_code
from llmbench.tasks.base import Item

AREA = "code_agentic"
N_ITEMS = 10
MIN_TESTS = 4
MAX_STEPS = 6
SYSTEM = (
    "Du bist ein Assistent mit Zugriff auf Werkzeuge. Löse die Programmieraufgabe, prüfe die "
    "Lösung mit den Werkzeugen und gib sie ab. Antworte am Ende kurz."
)
HINT = (
    "Du hast die Werkzeuge tests_ausfuehren (führt einen Teil der Tests aus) und abgeben "
    "(endgültige Lösung, nur einmal). Prüfe deine Lösung mit den Tests, verbessere sie bei "
    "Bedarf und gib sie dann ab."
)


def _call(name: str, **args: Any) -> dict[str, Any]:
    return {"function": {"name": name, "arguments": args}}


def _candidates() -> list[dict[str, Any]]:
    path = paths.ROOT / "tasks" / "code" / "implement.jsonl"
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if count_tests(d["spec"]["tests"]) >= MIN_TESTS:
            out.append(d)
    return out


def generate(seed: int, n: int) -> list[Item]:
    cands = _candidates()
    rng = random.Random(f"code_agentic-{seed}")
    picked = sorted(rng.sample(range(len(cands)), min(n, N_ITEMS, len(cands))))
    items: list[Item] = []
    for i, idx in enumerate(picked):
        d = cands[idx]
        spec = d["spec"]
        ref_code = extract_code(d["reference"])
        if ref_code is None:
            raise ValueError(f"{d['id']}: Referenz ohne Code")
        initial = {
            "tests": spec["tests"],
            "entrypoint": spec["entrypoint"],
            "timeout_s": spec.get("timeout_s", 10),
            "mem_mb": spec.get("mem_mb", 512),
        }
        env = CodeLab(initial)
        items.append(
            Item(
                id=f"{AREA}/implementieren/{seed}-{i}",
                area=AREA,
                subtype="implementieren",
                prompt=f"{d['prompt']}\n\n{HINT}",
                system=SYSTEM,
                tools=env.tools(),
                scorer="unit_tests",
                spec=dict(spec),
                reference=d["reference"],
                reference_tool_calls=[
                    _call("tests_ausfuehren", code=ref_code),
                    _call("abgeben", code=ref_code),
                ],
                difficulty=d.get("difficulty", "mittel"),
                meta={
                    "agent": {"env": "codelab", "initial_state": initial, "max_steps": MAX_STEPS},
                    "source_id": d["id"],
                },
            )
        )
    return items
