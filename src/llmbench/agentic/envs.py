"""Deterministische Mock-Umgebungen für Agentik-Aufgaben (reine Python-Klassen, kein I/O).

Jede Umgebung hält ihren gesamten Zustand in `state` (JSON-kompatibles dict), liefert
Ollama-Tool-Schemas (`tools()`) und führt Aufrufe aus (`call`). Ergebnisse sind JSON-Strings,
Fehler `{"fehler": "..."}` (nie Exceptions). Optionaler Fehlerinjektor `fail_once`:
der erste Aufruf des Tools liefert den Fehler, der Zustand bleibt unverändert.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TIME_RE = re.compile(r"([01]\d|2[0-3]):[0-5]\d")

_PY_TYPES: dict[str, type] = {"string": str, "integer": int}


@dataclass(frozen=True)
class ToolSpec:
    description: str
    params: dict[str, tuple[str, str]]  # name -> (JSON-Schema-Typ, Beschreibung)
    method: str


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _err(msg: str) -> str:
    return _dump({"fehler": msg})


class _Fehler(Exception):
    """Interner Abbruch mit Fehlermeldung (wird in call() zu Fehler-JSON)."""


class Env:
    """Basisklasse: Tool-Dispatch, Argumentprüfung, Fehlerinjektor."""

    name = ""
    TOOLS: dict[str, ToolSpec] = {}

    def __init__(
        self, state: dict[str, Any] | None = None, fail_once: dict[str, str] | None = None
    ) -> None:
        self.state: dict[str, Any] = copy.deepcopy(state) if state is not None else {}
        self.fail_once: dict[str, str] = dict(fail_once or {})
        self._init()

    def _init(self) -> None:
        """Hook für abgeleitete Zähler (nicht Teil von `state`)."""

    def tools(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, spec in self.TOOLS.items():
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": spec.description,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                p: {"type": t, "description": d}
                                for p, (t, d) in spec.params.items()
                            },
                            "required": list(spec.params),
                        },
                    },
                }
            )
        return out

    def call(self, name: str, args: Any) -> str:
        spec = self.TOOLS.get(name)
        if spec is None:
            return _err(f"Unbekanntes Tool: {name}")
        if not isinstance(args, dict):
            return _err("Argumente müssen ein Objekt sein")
        if name in self.fail_once:
            return _err(self.fail_once.pop(name))
        missing = [p for p in spec.params if p not in args]
        if missing:
            return _err(f"Fehlende Argumente: {', '.join(missing)}")
        extra = [a for a in args if a not in spec.params]
        if extra:
            return _err(f"Unbekannte Argumente: {', '.join(sorted(map(str, extra)))}")
        for p, (typ, _) in spec.params.items():
            v = args[p]
            if isinstance(v, bool) or not isinstance(v, _PY_TYPES[typ]):
                return _err(f"Argument '{p}' muss vom Typ {typ} sein")
        fn: Callable[..., Any] = getattr(self, spec.method)
        try:
            return _dump(fn(**args))
        except _Fehler as exc:
            return _err(str(exc))


# ---------------------------------------------------------------- Kalender


def _check_date(d: str) -> None:
    if not _DATE_RE.fullmatch(d):
        raise _Fehler(f"Ungültiges Datum '{d}' (erwartet JJJJ-MM-TT)")
    try:
        date.fromisoformat(d)
    except ValueError as exc:
        raise _Fehler(f"Ungültiges Datum '{d}'") from exc


def _check_time(t: str) -> None:
    if not _TIME_RE.fullmatch(t):
        raise _Fehler(f"Ungültige Uhrzeit '{t}' (erwartet HH:MM)")


class Kalender(Env):
    """state = {"termine": {id: {"titel", "datum", "start", "ende"}}}; neue IDs "t<n>"."""

    name = "kalender"
    TOOLS = {
        "termine_auflisten": ToolSpec(
            "Listet alle Termine eines Tages auf, sortiert nach Startzeit.",
            {"datum": ("string", "Datum im Format JJJJ-MM-TT")},
            "_auflisten",
        ),
        "termin_anlegen": ToolSpec(
            "Legt einen neuen Termin an. Überschneidungen mit anderen Terminen sind nicht erlaubt.",
            {
                "titel": ("string", "Titel des Termins"),
                "datum": ("string", "Datum im Format JJJJ-MM-TT"),
                "start": ("string", "Beginn im Format HH:MM"),
                "ende": ("string", "Ende im Format HH:MM"),
            },
            "_anlegen",
        ),
        "termin_loeschen": ToolSpec(
            "Löscht den Termin mit der angegebenen ID.",
            {"id": ("string", "ID des Termins, z. B. t3")},
            "_loeschen",
        ),
        "termin_verschieben": ToolSpec(
            "Verschiebt einen Termin auf neues Datum und neue Zeit. "
            "Überschneidungen sind nicht erlaubt.",
            {
                "id": ("string", "ID des Termins, z. B. t3"),
                "datum": ("string", "Neues Datum im Format JJJJ-MM-TT"),
                "start": ("string", "Neuer Beginn im Format HH:MM"),
                "ende": ("string", "Neues Ende im Format HH:MM"),
            },
            "_verschieben",
        ),
    }

    def _init(self) -> None:
        self.state.setdefault("termine", {})
        nums = [int(k[1:]) for k in self.state["termine"] if k[1:].isdigit()]
        self._next = max(nums, default=0) + 1

    def _slot(self, datum: str, start: str, ende: str, ignore: str | None = None) -> None:
        _check_date(datum)
        _check_time(start)
        _check_time(ende)
        if start >= ende:
            raise _Fehler("Ende muss nach dem Beginn liegen")
        for tid, t in self.state["termine"].items():
            if tid != ignore and t["datum"] == datum and start < t["ende"] and t["start"] < ende:
                raise _Fehler(
                    f"Konflikt mit Termin {tid} '{t['titel']}' ({t['start']}-{t['ende']})"
                )

    def _auflisten(self, datum: str) -> dict[str, Any]:
        _check_date(datum)
        rows = [{"id": tid, **t} for tid, t in self.state["termine"].items() if t["datum"] == datum]
        rows.sort(key=lambda r: (r["start"], r["id"]))
        return {"termine": rows}

    def _anlegen(self, titel: str, datum: str, start: str, ende: str) -> dict[str, Any]:
        if not titel.strip():
            raise _Fehler("Titel darf nicht leer sein")
        self._slot(datum, start, ende)
        tid = f"t{self._next}"
        self._next += 1
        self.state["termine"][tid] = {"titel": titel, "datum": datum, "start": start, "ende": ende}
        return {"ok": True, "id": tid}

    def _loeschen(self, id: str) -> dict[str, Any]:
        if id not in self.state["termine"]:
            raise _Fehler(f"Termin {id} nicht gefunden")
        del self.state["termine"][id]
        return {"ok": True}

    def _verschieben(self, id: str, datum: str, start: str, ende: str) -> dict[str, Any]:
        if id not in self.state["termine"]:
            raise _Fehler(f"Termin {id} nicht gefunden")
        self._slot(datum, start, ende, ignore=id)
        self.state["termine"][id].update(datum=datum, start=start, ende=ende)
        return {"ok": True}


# ---------------------------------------------------------------- Shop


class Shop(Env):
    """state = {"katalog": {pid: {name, kategorie, preis_cent}}, "lager": {pid: n},
    "warenkorb": {pid: menge}, "bestellungen": [{"positionen": {pid: menge}, "summe_cent"}]}."""

    name = "shop"
    TOOLS = {
        "produkt_suchen": ToolSpec(
            "Sucht Produkte, deren Name den Suchbegriff enthält (Groß-/Kleinschreibung egal). "
            "Liefert ID, Name, Preis in Cent und Lagerbestand.",
            {"suchbegriff": ("string", "Teil des Produktnamens")},
            "_suchen",
        ),
        "warenkorb_hinzufuegen": ToolSpec(
            "Legt eine Menge eines Produkts in den Warenkorb. "
            "Ausverkaufte oder nicht ausreichend vorrätige Produkte werden abgelehnt.",
            {
                "produkt_id": ("string", "ID des Produkts, z. B. p3"),
                "menge": ("integer", "Anzahl der Packungen (mindestens 1)"),
            },
            "_hinzufuegen",
        ),
        "warenkorb_anzeigen": ToolSpec(
            "Zeigt den Inhalt des Warenkorbs mit Mengen und Gesamtsumme in Cent.",
            {},
            "_anzeigen",
        ),
        "bestellen": ToolSpec(
            "Bestellt den gesamten Warenkorb. Danach ist der Warenkorb leer.",
            {},
            "_bestellen",
        ),
    }

    def _init(self) -> None:
        for k, v in (("katalog", {}), ("lager", {}), ("warenkorb", {}), ("bestellungen", [])):
            self.state.setdefault(k, v)

    def _summe(self, positionen: dict[str, int]) -> int:
        return sum(self.state["katalog"][p]["preis_cent"] * m for p, m in positionen.items())

    def _suchen(self, suchbegriff: str) -> dict[str, Any]:
        q = suchbegriff.strip().lower()
        if not q:
            raise _Fehler("Suchbegriff darf nicht leer sein")
        rows = [
            {
                "id": pid,
                "name": p["name"],
                "preis_cent": p["preis_cent"],
                "lager": self.state["lager"].get(pid, 0),
            }
            for pid, p in self.state["katalog"].items()
            if q in p["name"].lower()
        ]
        return {"produkte": rows}

    def _hinzufuegen(self, produkt_id: str, menge: int) -> dict[str, Any]:
        if produkt_id not in self.state["katalog"]:
            raise _Fehler(f"Produkt {produkt_id} nicht gefunden")
        if menge < 1:
            raise _Fehler("Menge muss mindestens 1 sein")
        lager = self.state["lager"].get(produkt_id, 0)
        if lager == 0:
            raise _Fehler(f"Produkt {produkt_id} ist ausverkauft")
        im_korb = self.state["warenkorb"].get(produkt_id, 0)
        if im_korb + menge > lager:
            raise _Fehler(f"Nur {lager} Stück von {produkt_id} vorrätig")
        self.state["warenkorb"][produkt_id] = im_korb + menge
        return {"ok": True}

    def _anzeigen(self) -> dict[str, Any]:
        korb = self.state["warenkorb"]
        return {"positionen": dict(korb), "summe_cent": self._summe(korb)}

    def _bestellen(self) -> dict[str, Any]:
        korb = self.state["warenkorb"]
        if not korb:
            raise _Fehler("Der Warenkorb ist leer")
        pos = dict(korb)
        summe = self._summe(pos)
        for pid, m in pos.items():
            self.state["lager"][pid] -= m
        self.state["bestellungen"].append({"positionen": pos, "summe_cent": summe})
        self.state["warenkorb"] = {}
        return {"ok": True, "bestellnummer": len(self.state["bestellungen"]), "summe_cent": summe}


# ---------------------------------------------------------------- Dateien


def _norm_path(p: str, name: str = "pfad") -> str:
    if not p.startswith("/") or "//" in p or p == "/" or p.endswith("/") or "/../" in p + "/":
        raise _Fehler(f"Ungültiger {name} '{p}' (absoluter Pfad ohne Schrägstrich am Ende)")
    return p


class Dateien(Env):
    """Virtuelles Dateisystem: state = {"dateien": {pfad: inhalt}}; Ordner sind implizit."""

    name = "dateien"
    TOOLS = {
        "auflisten": ToolSpec(
            "Listet die direkten Einträge eines Ordners auf (Dateien und Unterordner).",
            {"ordner": ("string", "Absoluter Ordnerpfad, z. B. /eingang")},
            "_auflisten",
        ),
        "lesen": ToolSpec(
            "Liest den Inhalt einer Datei.",
            {"pfad": ("string", "Absoluter Dateipfad")},
            "_lesen",
        ),
        "schreiben": ToolSpec(
            "Schreibt eine Datei mit dem angegebenen Inhalt (überschreibt vorhandene Dateien).",
            {
                "pfad": ("string", "Absoluter Dateipfad"),
                "inhalt": ("string", "Neuer Dateiinhalt"),
            },
            "_schreiben",
        ),
        "verschieben": ToolSpec(
            "Verschiebt eine Datei an einen neuen Pfad. Das Ziel darf noch nicht existieren.",
            {
                "quelle": ("string", "Absoluter Pfad der Datei"),
                "ziel": ("string", "Absoluter Zielpfad inklusive Dateiname"),
            },
            "_verschieben",
        ),
        "loeschen": ToolSpec(
            "Löscht eine Datei.",
            {"pfad": ("string", "Absoluter Dateipfad")},
            "_loeschen",
        ),
    }

    def _init(self) -> None:
        self.state.setdefault("dateien", {})

    def _auflisten(self, ordner: str) -> dict[str, Any]:
        base = ordner.rstrip("/") if ordner != "/" else ""
        if base and not base.startswith("/"):
            raise _Fehler(f"Ungültiger ordner '{ordner}'")
        names: dict[str, str] = {}
        for p in self.state["dateien"]:
            if p.startswith(base + "/"):
                rest = p[len(base) + 1 :]
                head, sep, _ = rest.partition("/")
                names[head] = "ordner" if sep else "datei"
        if not names:
            raise _Fehler(f"Ordner {ordner} nicht gefunden oder leer")
        return {"eintraege": [{"name": n, "typ": names[n]} for n in sorted(names)]}

    def _lesen(self, pfad: str) -> dict[str, Any]:
        _norm_path(pfad)
        if pfad not in self.state["dateien"]:
            raise _Fehler(f"Datei {pfad} nicht gefunden")
        return {"inhalt": self.state["dateien"][pfad]}

    def _schreiben(self, pfad: str, inhalt: str) -> dict[str, Any]:
        _norm_path(pfad)
        self.state["dateien"][pfad] = inhalt
        return {"ok": True}

    def _verschieben(self, quelle: str, ziel: str) -> dict[str, Any]:
        _norm_path(quelle, "quelle")
        _norm_path(ziel, "ziel")
        d = self.state["dateien"]
        if quelle not in d:
            raise _Fehler(f"Datei {quelle} nicht gefunden")
        if ziel in d:
            raise _Fehler(f"Ziel {ziel} existiert bereits")
        d[ziel] = d.pop(quelle)
        return {"ok": True}

    def _loeschen(self, pfad: str) -> dict[str, Any]:
        _norm_path(pfad)
        if pfad not in self.state["dateien"]:
            raise _Fehler(f"Datei {pfad} nicht gefunden")
        del self.state["dateien"][pfad]
        return {"ok": True}


ENVS: dict[str, type[Env]] = {"kalender": Kalender, "shop": Shop, "dateien": Dateien}


def make_env(
    name: str, initial_state: dict[str, Any], fail_once: dict[str, str] | None = None
) -> Env:
    if name == "codelab":  # lazy: codelab.py importiert dieses Modul
        from llmbench.agentic.codelab import CodeLab

        return CodeLab(initial_state, fail_once)
    if name not in ENVS:
        raise ValueError(f"Unbekannte Umgebung: {name}")
    return ENVS[name](initial_state, fail_once)
