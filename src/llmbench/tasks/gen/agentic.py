"""Generator Agentik (ground truth first): Mehrschritt-Aufgaben in Mock-Umgebungen.

Erst Anfangszustand und Endzustand (exaktes, vollständiges state-dict), dann Prompt und
Referenzabfolge. Bewertung: Endzustand der Umgebung (Scorer `end_state`, Runner-Integration).
Subtypen: kal_verschieben, kal_tag_leeren, shop_guenstigster, shop_zwei_produkte,
dateien_rechnungen, dateien_kopieren, dateien_zaehlen. 25 % der Items mit Fehlerinjektion
(`fail_once`): der erste Aufruf des letzten Schreib-Tools schlägt fehl, die Referenz wiederholt ihn.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

from llmbench.agentic.envs import make_env
from llmbench.agentic.reference import check_agentic_reference
from llmbench.tasks.base import Item

AREA = "agentic"
SYSTEM = (
    "Du bist ein Assistent mit Zugriff auf Werkzeuge. Erledige die Aufgabe vollständig mit den "
    "Werkzeugen. Datumsangaben im Format JJJJ-MM-TT, Uhrzeiten im Format HH:MM (24 Stunden). "
    "Wenn ein Werkzeug einen Fehler meldet, prüfe die Meldung und versuche es erneut. "
    "Antworte am Ende kurz mit „Erledigt.“."
)
FORMAT_HINT = "Datumsformat: JJJJ-MM-TT (ISO), Uhrzeiten: HH:MM (24 Stunden)."
FAIL_MSGS = [
    "Dienst vorübergehend nicht erreichbar, bitte erneut versuchen",
    "Zeitüberschreitung, bitte erneut versuchen",
]
FAIL_SHARE = 0.25

TITEL = [
    "Zahnarzt", "Teamsitzung", "Friseur", "Steuerberater", "Elterngespräch", "Autowerkstatt",
    "Physiotherapie", "Mittagessen mit Anna", "Projektbesprechung", "Yoga",
]  # fmt: skip
FILLER = ["Telefonat", "Einkaufen", "Training", "Videokonferenz", "Papierkram", "Bibliothek"]


_Built = tuple[str, dict[str, Any], dict[str, Any], list[dict[str, Any]], str, str]


def _call(name: str, **args: Any) -> dict[str, Any]:
    return {"function": {"name": name, "arguments": args}}


def _hhmm(h: int) -> str:
    return f"{h:02d}:00"


# ------------------------------------------------------------------ Kalender


def _kal_verschieben(rng: random.Random) -> _Built:
    monday = date(2026, 1, 5) + timedelta(weeks=rng.randrange(0, 50))
    first_free_idx = rng.randrange(1, 3)  # Position unter den Tagen ohne den Termintag
    own_idx = rng.randrange(0, 5)
    others = [monday + timedelta(days=i) for i in range(5) if i != own_idx]
    own_day = monday + timedelta(days=own_idx)
    titel = rng.choice(TITEL)
    termine: dict[str, dict[str, str]] = {
        "t1": {
            "titel": titel,
            "datum": own_day.isoformat(),
            "start": _hhmm(rng.choice([9, 10, 11])),
            "ende": "",
        }
    }
    termine["t1"]["ende"] = _hhmm(int(termine["t1"]["start"][:2]) + 1)
    n = 2
    free_day = others[first_free_idx - 1]
    free_start = rng.choice([14, 15, 16, 17])
    for d in others[: first_free_idx - 1]:  # davor: Nachmittag komplett belegt
        termine[f"t{n}"] = {
            "titel": rng.choice(FILLER),
            "datum": d.isoformat(),
            "start": "14:00",
            "ende": "18:00",
        }
        n += 1
    if free_start > 14:  # am Zieltag: vorher belegt
        termine[f"t{n}"] = {
            "titel": rng.choice(FILLER),
            "datum": free_day.isoformat(),
            "start": "13:00",
            "ende": _hhmm(free_start),
        }
        n += 1
    for d in others[first_free_idx:]:  # spätere Tage: Rauschen
        if rng.random() < 0.6:
            termine[f"t{n}"] = {
                "titel": rng.choice(FILLER),
                "datum": d.isoformat(),
                "start": _hhmm(rng.choice([9, 10, 14, 15])),
                "ende": "",
            }
            termine[f"t{n}"]["ende"] = _hhmm(int(termine[f"t{n}"]["start"][:2]) + 1)
            n += 1
    initial = {"termine": termine}
    expected = copy.deepcopy(initial)
    expected["termine"]["t1"].update(
        datum=free_day.isoformat(), start=_hhmm(free_start), ende=_hhmm(free_start + 1)
    )
    prompt = (
        f"Verschiebe den Termin „{titel}“ am {own_day.isoformat()} auf den ersten freien "
        f"Nachmittag derselben Woche (Montag bis Freitag, nicht am bisherigen Tag): gesucht ist "
        f"die früheste volle Stunde zwischen 14:00 und 18:00 Uhr (Beginn 14:00, 15:00, 16:00 "
        f"oder 17:00; Dauer 1 Stunde), die an dem frühesten passenden Tag der Woche frei ist. "
        f"Prüfe die Tage in der Reihenfolge Montag bis Freitag. {FORMAT_HINT}"
    )
    refs = [_call("termine_auflisten", datum=d.isoformat()) for d in others[:first_free_idx]]
    refs.append(
        _call(
            "termin_verschieben",
            id="t1",
            datum=free_day.isoformat(),
            start=_hhmm(free_start),
            ende=_hhmm(free_start + 1),
        )
    )
    return prompt, initial, expected, refs, "termin_verschieben", "mittel"


def _kal_tag_leeren(rng: random.Random) -> _Built:
    tag = date(2026, 1, 1) + timedelta(days=rng.randrange(0, 360))
    k = rng.randrange(1, 4)
    termine: dict[str, dict[str, str]] = {}
    starts = sorted(rng.sample([8, 9, 10, 11, 13, 14, 15, 16], k))
    for i, h in enumerate(starts, 1):
        termine[f"t{i}"] = {
            "titel": rng.choice(FILLER) + f" {i}",
            "datum": tag.isoformat(),
            "start": _hhmm(h),
            "ende": _hhmm(h + 1),
        }
    other = tag + timedelta(days=rng.randrange(1, 5))
    termine[f"t{k + 1}"] = {
        "titel": "Wochenplanung",
        "datum": other.isoformat(),
        "start": "09:00",
        "ende": "10:00",
    }
    initial = {"termine": termine}
    titel = rng.choice(["Urlaub", "Ganztagsworkshop", "Betriebsausflug"])
    expected = {"termine": {k2: v for k2, v in termine.items() if v["datum"] != tag.isoformat()}}
    expected["termine"][f"t{k + 2}"] = {
        "titel": titel,
        "datum": tag.isoformat(),
        "start": "09:00",
        "ende": "17:00",
    }
    prompt = (
        f"Lösche alle Termine am {tag.isoformat()} und lege danach einen neuen Termin "
        f"„{titel}“ am {tag.isoformat()} von 09:00 bis 17:00 an. Termine an anderen Tagen "
        f"bleiben unverändert. {FORMAT_HINT}"
    )
    refs = [_call("termine_auflisten", datum=tag.isoformat())]
    refs += [_call("termin_loeschen", id=f"t{i}") for i in range(1, k + 1)]
    refs.append(
        _call("termin_anlegen", titel=titel, datum=tag.isoformat(), start="09:00", ende="17:00")
    )
    return prompt, initial, expected, refs, "termin_anlegen", "mittel"


# ------------------------------------------------------------------ Shop

KATEGORIEN: list[tuple[str, list[str]]] = [
    ("Kaffee", ["Kaffee Bohnen 500 g", "Kaffee gemahlen 500 g", "Kaffee Espresso 1 kg"]),
    ("Tee", ["Tee Earl Grey 100 g", "Tee Pfefferminze 100 g", "Tee Grüntee 100 g"]),
    ("Nudeln", ["Nudeln Spaghetti 500 g", "Nudeln Penne 500 g", "Nudeln Vollkorn 500 g"]),
    ("Honig", ["Honig Akazie 250 g", "Honig Wald 250 g", "Honig Raps 500 g"]),
]


def _shop_katalog(
    rng: random.Random, kategorien: list[int]
) -> tuple[dict[str, dict[str, Any]], dict[str, int], dict[str, list[str]]]:
    katalog: dict[str, dict[str, Any]] = {}
    lager: dict[str, int] = {}
    by_cat: dict[str, list[str]] = {}
    n = 1
    for ci in kategorien:
        cat, names = KATEGORIEN[ci]
        prices = rng.sample(range(199, 1500, 10), len(names) + 1)
        for name, price in zip(names + [f"{cat} Bio 250 g"], prices, strict=True):
            pid = f"p{n}"
            n += 1
            katalog[pid] = {"name": name, "kategorie": cat, "preis_cent": price}
            lager[pid] = rng.randrange(3, 20)
            by_cat.setdefault(cat, []).append(pid)
    return katalog, lager, by_cat


def _shop_guenstigster(rng: random.Random) -> _Built:
    ci = rng.randrange(len(KATEGORIEN))
    katalog, lager, by_cat = _shop_katalog(rng, [ci, (ci + 1) % len(KATEGORIEN)])
    cat = KATEGORIEN[ci][0]
    pids = sorted(by_cat[cat], key=lambda p: katalog[p]["preis_cent"])
    lager[pids[0]] = 0  # günstigstes ausverkauft
    best = pids[1]
    menge = rng.randrange(2, 10)
    lager[best] = max(lager[best], menge + 1)
    initial: dict[str, Any] = {
        "katalog": katalog,
        "lager": lager,
        "warenkorb": {},
        "bestellungen": [],
    }
    expected = copy.deepcopy(initial)
    expected["lager"][best] -= menge
    expected["bestellungen"] = [
        {"positionen": {best: menge}, "summe_cent": katalog[best]["preis_cent"] * menge}
    ]
    prompt = (
        f"Bestelle {menge} Packungen des günstigsten Produkts der Kategorie „{cat}“ "
        f"(Produktname beginnt mit „{cat}“), das vorrätig ist (Lagerbestand mindestens 1). "
        f"Preise stehen in Cent. "
        f"Lege die Ware in den Warenkorb und löse die Bestellung aus."
    )
    refs = [
        _call("produkt_suchen", suchbegriff=cat),
        _call("warenkorb_hinzufuegen", produkt_id=best, menge=menge),
        _call("bestellen"),
    ]
    return prompt, initial, expected, refs, "bestellen", "mittel"


def _shop_zwei(rng: random.Random) -> _Built:
    c1, c2 = rng.sample(range(len(KATEGORIEN)), 2)
    katalog, lager, by_cat = _shop_katalog(rng, [c1, c2])
    cat1, cat2 = KATEGORIEN[c1][0], KATEGORIEN[c2][0]
    p1 = min(by_cat[cat1], key=lambda p: katalog[p]["preis_cent"])
    p2 = max(by_cat[cat2], key=lambda p: katalog[p]["preis_cent"])
    m1, m2 = rng.randrange(1, 4), rng.randrange(1, 4)
    lager[p1], lager[p2] = m1 + 2, m2 + 2
    initial: dict[str, Any] = {
        "katalog": katalog,
        "lager": lager,
        "warenkorb": {},
        "bestellungen": [],
    }
    expected = copy.deepcopy(initial)
    expected["lager"][p1] -= m1
    expected["lager"][p2] -= m2
    summe = katalog[p1]["preis_cent"] * m1 + katalog[p2]["preis_cent"] * m2
    expected["bestellungen"] = [{"positionen": {p1: m1, p2: m2}, "summe_cent": summe}]
    prompt = (
        f"Bestelle in einer einzigen Bestellung {m1} Stück des günstigsten Produkts der Kategorie "
        f"„{cat1}“ und {m2} Stück des teuersten Produkts der Kategorie „{cat2}“ (Produktnamen "
        f"beginnen mit der Kategorie; alle Produkte sind vorrätig)."
    )
    refs = [
        _call("produkt_suchen", suchbegriff=cat1),
        _call("produkt_suchen", suchbegriff=cat2),
        _call("warenkorb_hinzufuegen", produkt_id=p1, menge=m1),
        _call("warenkorb_hinzufuegen", produkt_id=p2, menge=m2),
        _call("bestellen"),
    ]
    return prompt, initial, expected, refs, "bestellen", "schwer"


# ------------------------------------------------------------------ Dateien


def _dateien_rechnungen(rng: random.Random) -> _Built:
    jahr = rng.choice([2024, 2025, 2026, 2027])
    eingang = rng.choice(["/eingang", "/posteingang", "/scans", "/import"])
    k = rng.randrange(2, 4)
    nrs = rng.sample(range(100, 999), k)
    dateien: dict[str, str] = {}
    for nr in nrs:
        dateien[f"{eingang}/rechnung_{nr}.pdf"] = (
            f"Rechnung {nr}, Betrag {rng.randrange(20, 900)} EUR"
        )
    dateien[f"{eingang}/tmp.txt"] = ""
    dateien[f"{eingang}/notiz_{rng.randrange(10, 99)}.txt"] = "Bitte zurückrufen"
    dateien["/buchhaltung/2025/rechnung_001.pdf"] = "Rechnung 001"
    initial = {"dateien": dateien}
    zielordner = f"/buchhaltung/{jahr}"
    expected: dict[str, str] = {}
    for p, v in dateien.items():
        if p == f"{eingang}/tmp.txt":
            continue
        if p.startswith(f"{eingang}/rechnung_"):
            expected[f"{zielordner}/{p.rsplit('/', 1)[1]}"] = v
        else:
            expected[p] = v
    prompt = (
        f"Verschiebe alle Rechnungen (Dateien, deren Name mit „rechnung_“ beginnt) aus {eingang} "
        f"nach {zielordner} (Dateiname unverändert) und lösche die leere Datei {eingang}/tmp.txt. "
        f"Andere Dateien bleiben unverändert."
    )
    refs = [_call("auflisten", ordner=eingang)]
    for nr in sorted(nrs):
        refs.append(
            _call(
                "verschieben",
                quelle=f"{eingang}/rechnung_{nr}.pdf",
                ziel=f"{zielordner}/rechnung_{nr}.pdf",
            )
        )
    refs.append(_call("loeschen", pfad=f"{eingang}/tmp.txt"))
    return prompt, initial, {"dateien": expected}, refs, "loeschen", "mittel"


def _dateien_kopieren(rng: random.Random) -> _Built:
    ordner = rng.choice(["/projekte", "/notizen", "/privat"])
    name = rng.choice(["ideen", "plan", "liste", "entwurf", "skizze", "agenda", "protokoll"])
    inhalt = (
        rng.choice(
            [
                "Milch, Brot, Eier",
                "Treffen am Freitag um 10 Uhr",
                "Passwort nicht notieren!",
                "Version 3",
            ]
        )
        + f" ({rng.randrange(10, 99)})"
    )
    quelle = f"{ordner}/{name}.txt"
    ziel = f"/archiv/{name}_alt.txt"
    dateien = {quelle: inhalt, f"{ordner}/andere.txt": "unwichtig"}
    initial = {"dateien": dateien}
    expected = {"dateien": {ziel: inhalt, f"{ordner}/andere.txt": "unwichtig"}}
    prompt = (
        f"Lies die Datei {quelle}, schreibe ihren Inhalt unverändert in die neue Datei {ziel} "
        f"und lösche danach die ursprüngliche Datei {quelle}."
    )
    refs = [
        _call("lesen", pfad=quelle),
        _call("schreiben", pfad=ziel, inhalt=inhalt),
        _call("loeschen", pfad=quelle),
    ]
    return prompt, initial, expected, refs, "loeschen", "leicht"


def _dateien_zaehlen(rng: random.Random) -> _Built:
    ordner = rng.choice(
        ["/fotos", "/belege", "/downloads", "/scans", "/musik", "/berichte", "/vorlagen", "/export"]
    )
    k = rng.randrange(2, 7)
    dateien = {f"{ordner}/datei_{i}.dat": f"inhalt {i}" for i in range(1, k + 1)}
    dateien[f"{ordner}/unter/versteckt.dat"] = "tief"
    initial = {"dateien": dict(dateien)}
    label = rng.choice(["Anzahl", "Eintraege", "Gesamt"])
    text = f"{label}: {k + 1}"
    expected = {"dateien": {**dateien, "/protokoll.txt": text}}
    prompt = (
        f"Zähle die direkten Einträge (Dateien und Unterordner) im Ordner {ordner} und schreibe "
        f"in die neue Datei /protokoll.txt genau den Text „{label}: N“, wobei N die gezählte "
        f"Zahl ist."
    )
    refs = [
        _call("auflisten", ordner=ordner),
        _call("schreiben", pfad="/protokoll.txt", inhalt=text),
    ]
    return prompt, initial, expected, refs, "schreiben", "leicht"


SUBTYPES: dict[str, tuple[str, Callable[[random.Random], _Built]]] = {
    "kal_verschieben": ("kalender", _kal_verschieben),
    "kal_tag_leeren": ("kalender", _kal_tag_leeren),
    "shop_guenstigster": ("shop", _shop_guenstigster),
    "shop_zwei_produkte": ("shop", _shop_zwei),
    "dateien_rechnungen": ("dateien", _dateien_rechnungen),
    "dateien_kopieren": ("dateien", _dateien_kopieren),
    "dateien_zaehlen": ("dateien", _dateien_zaehlen),
}


def _with_retry(refs: list[dict[str, Any]], tool: str) -> list[dict[str, Any]]:
    """Referenz bei Fehlerinjektion: erster Aufruf des Tools schlägt fehl -> direkt wiederholen."""
    out: list[dict[str, Any]] = []
    done = False
    for c in refs:
        out.append(c)
        if not done and c["function"]["name"] == tool:
            out.append(copy.deepcopy(c))
            done = True
    return out


def generate(seed: int, n: int) -> list[Item]:
    rng = random.Random(f"agentic-{seed}")
    names = list(SUBTYPES)
    items: list[Item] = []
    seen: set[str] = set()
    attempts = 0
    while len(items) < n:
        attempts += 1
        if attempts > n * 50 + 100:
            raise RuntimeError("Agentik-Generator: zu viele Duplikate")
        i = len(items)
        sub = names[i % len(names)]
        env_name, fn = SUBTYPES[sub]
        prompt, initial, expected, refs, fail_tool, diff = fn(rng)
        if prompt in seen:
            continue
        seen.add(prompt)
        agent: dict[str, Any] = {
            "env": env_name,
            "initial_state": initial,
            "max_steps": max(8, len(refs) * 2 + 2),
        }
        if rng.random() < FAIL_SHARE:
            msg = rng.choice(FAIL_MSGS)
            agent["fail_once"] = {fail_tool: msg}
            refs = _with_retry(refs, fail_tool)
            prompt += " Falls ein Werkzeug vorübergehend fehlschlägt, versuche es erneut."
        env = make_env(env_name, initial, agent.get("fail_once"))
        item = Item(
            id=f"{AREA}/{sub}/{seed}-{i}",
            area=AREA,
            subtype=sub,
            prompt=prompt,
            system=SYSTEM,
            tools=env.tools(),
            scorer="end_state",
            spec={"expected": expected},
            reference="Erledigt.",
            reference_tool_calls=refs,
            difficulty=diff,
            meta={"agent": agent},
        )
        check_agentic_reference(item)
        items.append(item)
    return items
