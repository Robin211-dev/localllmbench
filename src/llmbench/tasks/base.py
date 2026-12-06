"""Gemeinsame Item-Schnittstelle aller Aufgabenbereiche (M3, Hauptagent).

Regeln (ADR-005, ADR-009, ADR-016):
- Aufgaben nur auf Deutsch, Zero-shot (keine Few-shots → keine Leakage zwischen Items).
- Jedes Item deklariert genau einen Scorer + spec (siehe llmbench.scorers).
- Generatoren arbeiten "ground truth first": erst Daten/Lösung, dann Text.
- Jedes Item hat eine Referenzantwort; die Test-Suite prüft für JEDES Item:
  score(reference) == correct und score(perturbed) != correct.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from llmbench.scorers import SCORERS
from llmbench.scorers.base import ModelOutput, Score, Verdict, score

# Einheitliche Formatanweisung für Scorer mit Antwortzeile (label, number, date, exact).
ANSWER_LINE_HINT = (
    "Gib deine endgültige Antwort am Ende in einer eigenen Zeile im Format „Antwort: …“ an."
)

AREAS: dict[str, str] = {
    "extraction": "Extraktion",
    "classification": "Klassifikation & Routing",
    "instruction": "Instruction Following",
    "math_logic": "Rechnen & Logik",
    "long_context": "Langer Kontext",
    "summary": "Zusammenfassung",
    "structured": "Strukturierte Ausgabe",
    "tool_calling": "Tool-Calling",
    "agentic": "Agentische Abläufe",
    "german": "Deutsche Sprache",
    "abstention": "Enthaltung",
    "injection": "Prompt-Injection",
    "code": "Code",
    "code_agentic": "Code (Mehrschritt)",
}


@dataclass(frozen=True)
class Item:
    id: str  # eindeutig, stabil: "<area>/<subtype>/<seed>-<index>" oder "<area>/h/<nr>"
    area: str  # Schlüssel aus AREAS
    subtype: str  # z. B. "rechnung", "prozent", "kasus"
    prompt: str  # vollständiger User-Prompt (deutsch), inkl. Formatanweisung
    scorer: str  # Name in SCORERS
    spec: dict[str, Any]
    reference: str  # Referenzantwort (content), muss mit score -> correct bewertet werden
    system: str | None = None
    tools: list[dict[str, Any]] | None = None  # Ollama-Tool-Schemas (M4)
    reference_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    source: str = "generator"  # "generator" | "handwritten" | "legacy"
    difficulty: str = "mittel"  # "leicht" | "mittel" | "schwer"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.area not in AREAS:
            raise ValueError(f"Unbekannter Bereich: {self.area}")
        if self.scorer not in SCORERS:
            raise ValueError(f"Unbekannter Scorer: {self.scorer}")
        if self.source not in {"generator", "handwritten", "legacy"}:
            raise ValueError(f"Unbekannte Quelle: {self.source}")
        if self.difficulty not in {"leicht", "mittel", "schwer"}:
            raise ValueError(f"Unbekannte Schwierigkeit: {self.difficulty}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "area": self.area,
            "subtype": self.subtype,
            "prompt": self.prompt,
            "system": self.system,
            "tools": self.tools,
            "scorer": self.scorer,
            "spec": self.spec,
            "reference": self.reference,
            "reference_tool_calls": self.reference_tool_calls,
            "source": self.source,
            "difficulty": self.difficulty,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Item:
        return cls(
            id=d["id"],
            area=d["area"],
            subtype=d["subtype"],
            prompt=d["prompt"],
            scorer=d["scorer"],
            spec=d["spec"],
            reference=d["reference"],
            system=d.get("system"),
            tools=d.get("tools"),
            reference_tool_calls=d.get("reference_tool_calls") or [],
            source=d.get("source", "generator"),
            difficulty=d.get("difficulty", "mittel"),
            meta=d.get("meta") or {},
        )

    def content_hash(self) -> str:
        """Hash über Prompt+Scorer+Spec: ändert sich, wenn sich die Aufgabe ändert."""
        blob = json.dumps(
            [self.prompt, self.system, self.tools, self.scorer, self.spec],
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def score(self, output: ModelOutput) -> Score:
        spec = self.spec
        if self.scorer == "end_state":
            raise ValueError("end_state-Items werden vom Agentik-Runner bewertet (M4)")
        return score(self.scorer, output, spec)

    def reference_output(self) -> ModelOutput:
        return ModelOutput(content=self.reference, tool_calls=list(self.reference_tool_calls))


class Generator(Protocol):
    """Ein Bereichsgenerator: deterministisch für (seed, n)."""

    area: str

    def generate(self, seed: int, n: int) -> list[Item]: ...


GeneratorFn = Callable[[int, int], list[Item]]


def check_reference(item: Item) -> Score:
    """Prüft, dass die Referenzantwort als correct bewertet wird (für Tests/Validierung)."""
    s = item.score(item.reference_output())
    if s.verdict is not Verdict.CORRECT:
        raise AssertionError(f"{item.id}: Referenz nicht korrekt bewertet: {s.detail}")
    return s
