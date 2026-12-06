"""Umgebung `CodeLab`: Code-Mehrschritt (Tests ausführen, Lösung abgeben) und Episodenbewertung.

state = {"abgabe": None | str, "testlaeufe": int}. Die Testkonfiguration (`tests`, `entrypoint`,
`timeout_s`, `mem_mb`) steht im Anfangszustand, wird aber nicht in `state` übernommen. Sichtbar
ist die erste Hälfte (aufgerundet) der Testfunktionen; bewertet wird gegen alle Tests.
"""

from __future__ import annotations

import ast
import math
from typing import Any

from llmbench.agentic.envs import Env, ToolSpec, _Fehler
from llmbench.sandbox import run_tests
from llmbench.scorers.base import ModelOutput, Score, Verdict, wrong
from llmbench.scorers.end_state import score_state
from llmbench.scorers.unit_tests import score_unit_tests

MSG_MAX = 300
BROKEN_CODE = "def f():\n    pass\n"
_SPEC_KEYS = ("tests", "entrypoint", "timeout_s", "mem_mb")


def _is_test(node: ast.stmt) -> bool:
    return isinstance(node, ast.FunctionDef) and node.name.startswith("test_")


def count_tests(tests: str) -> int:
    return sum(1 for n in ast.parse(tests).body if _is_test(n))


def visible_tests(tests: str) -> str:
    """Testquelltext mit nur der ersten Hälfte (aufgerundet) der Testfunktionen."""
    tree = ast.parse(tests)
    keep = math.ceil(sum(1 for n in tree.body if _is_test(n)) / 2)
    seen = 0
    body: list[ast.stmt] = []
    for n in tree.body:
        if _is_test(n):
            seen += 1
            if seen > keep:
                continue
        body.append(n)
    tree.body = body
    return ast.unparse(tree) + "\n"


class CodeLab(Env):
    name = "codelab"
    TOOLS = {
        "tests_ausfuehren": ToolSpec(
            "Führt einen Teil der Tests (die sichtbaren Tests) gegen den übergebenen Code aus "
            "und meldet bestandene und fehlgeschlagene Tests.",
            {"code": ("string", "Vollständiger Python-Code der Lösung")},
            "_tests_ausfuehren",
        ),
        "abgeben": ToolSpec(
            "Gibt den Code als endgültige Lösung ab. Das ist nur einmal möglich.",
            {"code": ("string", "Vollständiger Python-Code der Lösung")},
            "_abgeben",
        ),
    }

    def _init(self) -> None:
        s = self.state
        self._tests: str = str(s.pop("tests", ""))
        self._entry: str = str(s.pop("entrypoint", ""))
        self._timeout_s: float = float(s.pop("timeout_s", 10))
        self._mem_mb: int = int(s.pop("mem_mb", 512))
        s.setdefault("abgabe", None)
        s.setdefault("testlaeufe", 0)
        self._visible = visible_tests(self._tests) if self._tests else ""

    def _tests_ausfuehren(self, code: str) -> dict[str, Any]:
        self.state["testlaeufe"] += 1
        res = run_tests(
            code,
            self._visible,
            entrypoint=self._entry,
            timeout_s=self._timeout_s,
            mem_mb=self._mem_mb,
        )
        if res.status != "ok":
            raise _Fehler(f"{res.status}: {res.message}"[:MSG_MAX])
        ok = [r["name"] for r in res.results if r.get("ok")]
        bad = [
            {
                "test": r.get("name"),
                "meldung": f"{r.get('error_type', '')}: {r.get('message', '')}"[:MSG_MAX],
            }
            for r in res.results
            if not r.get("ok")
        ]
        return {"bestanden": ok, "fehlgeschlagen": bad, "gesamt": res.total}

    def _abgeben(self, code: str) -> dict[str, Any]:
        if self.state["abgabe"] is not None:
            raise _Fehler("Es wurde bereits eine Lösung abgegeben")
        self.state["abgabe"] = code
        return {"ok": True}


def score_episode(env: Env, item: Any) -> Score:
    """Bewertung am Episodenende: Standard Endzustand; CodeLab alle Tests per `unit_tests`."""
    if isinstance(env, CodeLab):
        code = env.state["abgabe"]
        if code is None:
            return wrong("keine Abgabe")
        spec = {k: item.spec[k] for k in _SPEC_KEYS if k in item.spec}
        return score_unit_tests(ModelOutput(content=f"```python\n{code}\n```"), spec)
    return score_state(env.state, item.spec["expected"])


def check_codelab_reference(item: Any) -> None:
    """Kaputte Abgabe muss als wrong gewertet werden (Teil von `tasks validate`)."""
    ag = item.meta["agent"]
    bad = CodeLab(ag["initial_state"])
    bad.call("abgeben", {"code": BROKEN_CODE})
    if score_episode(bad, item).verdict is not Verdict.WRONG:
        raise AssertionError(f"{item.id}: kaputte Abgabe nicht als wrong bewertet")
