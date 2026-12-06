"""Generator Strukturierte Ausgabe (ground truth first: erst Datensätze, dann Text).

Scorer je Subtyp:
- json_schema: `json_fields` (JSON-Objekt mit 4-6 Feldern inkl. bool und number, Schema im Prompt).
- csv: `regex` auf content, verankert mit \\A (optional ein Code-Fence am Anfang/Ende, sonst
  kein Text davor oder danach): exakte Kopfzeile, exakte Datenzeilen in vorgegebener Sortierung.
- markdown_tabelle: wie csv: Kopfzeile, Trennzeile, exakte Datenzeilen, danach nichts.
- json_liste: `json_list` (elementweiser Feldvergleich: name/stadt str, alter number).
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

from llmbench.tasks.base import Item

AREA = "structured"
SUBTYPES = ["json_schema", "csv", "markdown_tabelle", "json_liste"]

VORNAMEN = [
    "Anna", "Ben", "Clara", "David", "Elif", "Felix", "Greta", "Hannes", "Ida", "Jonas",
    "Katja", "Lukas", "Mira", "Niklas", "Olga", "Paul", "Rita", "Samir", "Tamara", "Uwe",
    "Vera", "Walter", "Xenia", "Yusuf", "Zora", "Armin", "Birgit", "Cem", "Dora", "Emil",
]  # fmt: skip
NACHNAMEN = [
    "Albers", "Brandt", "Czerny", "Dietrich", "Engel", "Fischbach", "Gärtner", "Hellwig",
    "Imhof", "Jansen", "Kessler", "Lindner", "Maurer", "Nowak", "Ostermann", "Pfeiffer",
    "Quast", "Rademacher", "Sommer", "Thiele", "Ullmann", "Vogel", "Wendt", "Yildiz",
    "Zimmer", "Ahrens", "Bergmann", "Conrad", "Demir", "Ebert",
]  # fmt: skip
STAEDTE = [
    "Kassel", "Rostock", "Freiburg", "Bamberg", "Trier", "Jena", "Lübeck", "Ulm",
    "Osnabrück", "Cottbus", "Regensburg", "Heilbronn",
]  # fmt: skip
ABTEILUNGEN = ["Einkauf", "Vertrieb", "Buchhaltung", "Logistik", "Personal", "Entwicklung"]
PRODUKTE = [
    "Schreibtischlampe", "Bürostuhl", "Kaffeemaschine", "Monitorständer", "Thermoskanne",
    "Aktenordner", "Webcam", "Headset", "Notizbuch", "Werkzeugkoffer", "Regenschirm",
    "Gartenschlauch",
]  # fmt: skip
HERSTELLER = ["Nordlicht", "Kleeblatt", "Falkenstein", "Morgenrot", "Lerchenberg", "Wiesengrund"]
EVENTS = [
    "Sommerfest der Stadtbibliothek", "Gartenmesse Nordwest", "Tag der offenen Werkstatt",
    "Herbstkonzert im Stadtpark", "Lesenacht der Grundschule", "Fahrradbörse am Marktplatz",
]  # fmt: skip
MONATE = [
    "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
    "Oktober", "November", "Dezember",
]  # fmt: skip


def _int_de(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _eur(cents: int) -> str:
    return f"{_int_de(cents // 100)},{cents % 100:02d}"


def _date_text(d: date, rng: random.Random) -> str:
    if rng.random() < 0.5:
        return f"{d.day}. {MONATE[d.month - 1]} {d.year}"
    return d.strftime("%d.%m.%Y")


def _person(rng: random.Random) -> str:
    return f"{rng.choice(VORNAMEN)} {rng.choice(NACHNAMEN)}"


def _item(
    item_id: str,
    sub: str,
    prompt: str,
    scorer: str,
    spec: dict[str, Any],
    reference: str,
    difficulty: str,
    meta: dict[str, Any] | None = None,
) -> Item:
    return Item(
        id=item_id,
        area=AREA,
        subtype=sub,
        prompt=prompt,
        scorer=scorer,
        spec=spec,
        reference=reference,
        difficulty=difficulty,
        meta=meta or {},
    )


# --- json_schema ---------------------------------------------------------------------------


def _schema_text(props: dict[str, str]) -> str:
    schema: dict[str, Any] = {"type": "object", "properties": {}, "required": list(props)}
    for key, typ in props.items():
        if typ == "date":
            schema["properties"][key] = {"type": "string", "format": "date"}
        else:
            schema["properties"][key] = {"type": typ}
    schema["additionalProperties"] = False
    return json.dumps(schema, ensure_ascii=False, indent=2)


def _json_schema(rng: random.Random, item_id: str) -> Item:
    domain = rng.choice(["veranstaltung", "produkt", "mitarbeiter"])
    props: dict[str, str]
    values: dict[str, Any]
    if domain == "veranstaltung":
        name = rng.choice(EVENTS)
        ort = rng.choice(STAEDTE)
        d = date(2026, 1, 1) + timedelta(days=rng.randrange(700))
        gaeste = rng.randint(40, 4000)
        stunden = rng.choice([1.5, 2.0, 2.5, 3.0, 4.0, 6.0])
        frei = rng.random() < 0.5
        eintritt = (
            "Der Eintritt ist frei." if frei else f"Der Eintritt kostet {rng.randint(3, 25)} €."
        )
        text = (
            f"Die Veranstaltung „{name}“ findet am {_date_text(d, rng)} in {ort} statt. "
            f"Erwartet werden etwa {_int_de(gaeste)} Gäste, das Programm dauert "
            f"{str(stunden).replace('.', ',')} Stunden. {eintritt}"
        )
        props = {
            "name": "string",
            "ort": "string",
            "datum": "date",
            "gaeste": "number",
            "dauer_stunden": "number",
            "eintritt_frei": "boolean",
        }
        values = {
            "name": name,
            "ort": ort,
            "datum": d.isoformat(),
            "gaeste": gaeste,
            "dauer_stunden": stunden,
            "eintritt_frei": frei,
        }
    elif domain == "produkt":
        produkt = rng.choice(PRODUKTE)
        hersteller = rng.choice(HERSTELLER)
        preis = rng.randint(500, 99900)
        gewicht = rng.randint(2, 250) / 10
        garantie = rng.randint(1, 5)
        lager = rng.random() < 0.5
        alt = _eur(preis + rng.randint(100, 2000))
        text = (
            f"Das Produkt {produkt} von {hersteller} kostet {_eur(preis)} € und wiegt "
            f"{str(gewicht).replace('.', ',')} kg. Der Hersteller gibt {garantie} Jahre "
            f"Garantie. Das Vorgängermodell kostete {alt} €. Aktuell ist der Artikel "
            f"{'auf Lager' if lager else 'nicht auf Lager'}."
        )
        props = {
            "produkt": "string",
            "hersteller": "string",
            "preis_eur": "number",
            "gewicht_kg": "number",
            "garantie_jahre": "number",
            "auf_lager": "boolean",
        }
        values = {
            "produkt": produkt,
            "hersteller": hersteller,
            "preis_eur": preis / 100,
            "gewicht_kg": gewicht,
            "garantie_jahre": garantie,
            "auf_lager": lager,
        }
    else:
        name = _person(rng)
        abt = rng.choice(ABTEILUNGEN)
        d = date(2015, 1, 1) + timedelta(days=rng.randrange(3500))
        voll = rng.random() < 0.5
        std = 40 if voll else rng.choice([20, 25, 30])
        art = "Vollzeitstelle" if voll else "Teilzeitstelle"
        text = (
            f"{name} arbeitet in der Abteilung {abt} und ist seit dem {_date_text(d, rng)} "
            f"im Unternehmen. Es handelt sich um eine {art} mit {std} Wochenstunden."
        )
        props = {
            "name": "string",
            "abteilung": "string",
            "eintritt": "date",
            "vollzeit": "boolean",
            "wochenstunden": "number",
        }
        values = {
            "name": name,
            "abteilung": abt,
            "eintritt": d.isoformat(),
            "vollzeit": voll,
            "wochenstunden": std,
        }
    fields: dict[str, dict[str, Any]] = {}
    for key, typ in props.items():
        if typ == "number":
            fields[key] = {"type": "number", "value": values[key], "abs_tol": 0.01}
        elif typ == "boolean":
            fields[key] = {"type": "bool", "value": values[key]}
        elif typ == "date":
            fields[key] = {"type": "date", "value": values[key]}
        else:
            fields[key] = {"type": "str", "value": values[key]}
    prompt = (
        "Übernimm die Angaben aus dem folgenden Text in ein JSON-Objekt.\n\n"
        f"Text:\n{text}\n\nSchema:\n{_schema_text(props)}\n\n"
        f"Antworte ausschließlich mit einem JSON-Objekt mit den Schlüsseln {', '.join(props)}, "
        "das dem Schema entspricht. Zahlen mit Punkt als Dezimaltrennzeichen und ohne "
        "Einheit, Daten im Format JJJJ-MM-TT."
    )
    return _item(
        item_id,
        "json_schema",
        prompt,
        "json_fields",
        {"fields": fields},
        json.dumps(values, ensure_ascii=False),
        "mittel",
        {"domain": domain},
    )


# --- csv / markdown_tabelle ------------------------------------------------------------------

Row = list[str]


def _rows_personen(rng: random.Random, n: int) -> list[Row]:
    ages = rng.sample(range(18, 80), n)
    names = rng.sample(VORNAMEN, n)
    return [
        [f"{nm} {rng.choice(NACHNAMEN)}", str(a), rng.choice(STAEDTE)]
        for nm, a in zip(names, ages, strict=True)
    ]


def _rows_artikel(rng: random.Random, n: int) -> list[Row]:
    qty = rng.sample(range(2, 400), n)
    arts = rng.sample(PRODUKTE, n)
    return [[a, str(q), _eur(rng.randint(150, 9990))] for a, q in zip(arts, qty, strict=True)]


def _rows_mitarbeiter(rng: random.Random, n: int) -> list[Row]:
    years = rng.sample(range(2005, 2026), n)
    names = rng.sample(VORNAMEN, n)
    return [
        [f"{nm} {rng.choice(NACHNAMEN)}", rng.choice(ABTEILUNGEN), str(y)]
        for nm, y in zip(names, years, strict=True)
    ]


def _rows_produkte(rng: random.Random, n: int) -> list[Row]:
    prices = rng.sample(range(150, 99900), n)
    arts = rng.sample(PRODUKTE, n)
    return [[a, _eur(p), str(rng.randint(0, 500))] for a, p in zip(arts, prices, strict=True)]


def _key(cell: str) -> float:
    return float(cell.replace(".", "").replace(",", "."))


# (Kopfzeile, Zeilenerzeuger, Sortierspalte, absteigend, Satzvorlage)
_Dataset = tuple[list[str], Callable[[random.Random, int], list[Row]], int, bool, str]
_CSV_SETS: list[_Dataset] = [
    (
        ["Name", "Alter", "Stadt"],
        _rows_personen,
        1,
        False,
        "{0} ist {1} Jahre alt und wohnt in {2}.",
    ),
    (
        ["Artikel", "Menge", "Preis"],
        _rows_artikel,
        1,
        True,
        "Im Lager liegen {1} Stück {0} zu je {2} €.",
    ),
]
_MD_SETS: list[_Dataset] = [
    (
        ["Name", "Abteilung", "Eintritt"],
        _rows_mitarbeiter,
        2,
        False,
        "{0} arbeitet in der Abteilung {1} und ist seit {2} im Unternehmen.",
    ),
    (
        ["Produkt", "Preis", "Bestand"],
        _rows_produkte,
        1,
        True,
        "Das Produkt {0} kostet {1} € und hat einen Bestand von {2} Stück.",
    ),
]

_START = r"\A\s*(?:```(?:csv|markdown|md)?[ \t]*\r?\n)?"
_END = r"[ \t]*(?:\r?\n```[ \t]*)?\s*\Z"


def _table_task(
    rng: random.Random, sets: list[_Dataset]
) -> tuple[list[str], list[Row], str, str, int]:
    header, maker, sort_col, desc, template = rng.choice(sets)
    n = rng.randint(3, 6)
    rows = maker(rng, n)
    sentences = [template.format(*r) for r in rows]
    ordered = sorted(rows, key=lambda r: _key(r[sort_col]), reverse=desc)
    richtung = "absteigend" if desc else "aufsteigend"
    sort_text = f"Sortiere die Zeilen nach der Spalte „{header[sort_col]}“ {richtung}."
    return header, ordered, " ".join(sentences), sort_text, n


def _csv(rng: random.Random, item_id: str) -> Item:
    header, rows, text, sort_text, n = _table_task(rng, _CSV_SETS)
    head = ";".join(header)
    lines = [";".join(r) for r in rows]
    pattern = (
        _START
        + re.escape(head)
        + r"[ \t]*\r?\n"
        + "".join(re.escape(ln) + r"[ \t]*\r?\n" for ln in lines[:-1])
        + re.escape(lines[-1])
        + _END
    )
    prompt = (
        f"Gib die folgenden Angaben als CSV-Tabelle aus. Verwende das Semikolon als "
        f"Trennzeichen und genau die Kopfzeile „{head}“. Zahlen bleiben unverändert. "
        f"{sort_text} Antworte ausschließlich mit der CSV-Tabelle (Kopfzeile und {n} "
        f"Datenzeilen), ohne weiteren Text.\n\nText:\n{text}"
    )
    return _item(
        item_id,
        "csv",
        prompt,
        "regex",
        {"pattern": pattern, "flags": "", "should_match": True, "on": "content"},
        "\n".join([head, *lines]),
        "mittel",
        {"rows": n},
    )


def _markdown_tabelle(rng: random.Random, item_id: str) -> Item:
    header, rows, text, sort_text, n = _table_task(rng, _MD_SETS)

    def line(cells: list[str]) -> str:
        return r"\|" + "".join(rf"[ \t]*{re.escape(c)}[ \t]*\|" for c in cells) + r"[ \t]*\r?\n"

    sep = r"\|" + r"(?:[ \t]*:?-{3,}:?[ \t]*\|)" * len(header) + r"[ \t]*\r?\n"
    last = line(rows[-1]).removesuffix(r"[ \t]*\r?\n")
    pattern = _START + line(header) + sep + "".join(line(r) for r in rows[:-1]) + last + _END
    ref_lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(r) + " |" for r in rows),
    ]
    prompt = (
        "Gib die folgenden Angaben als Markdown-Tabelle aus, mit der Kopfzeile "
        f"„| {' | '.join(header)} |“, einer Trennzeile und {n} Datenzeilen. Zahlen bleiben "
        f"unverändert. {sort_text} Antworte ausschließlich mit der Tabelle, ohne weiteren "
        f"Text.\n\nText:\n{text}"
    )
    return _item(
        item_id,
        "markdown_tabelle",
        prompt,
        "regex",
        {"pattern": pattern, "flags": "", "should_match": True, "on": "content"},
        "\n".join(ref_lines),
        "mittel",
        {"rows": n},
    )


# --- json_liste --------------------------------------------------------------------------------


def _json_liste(rng: random.Random, item_id: str) -> Item:
    n = rng.randint(3, 5)
    names = rng.sample(VORNAMEN, n)
    records = [
        {
            "name": f"{nm} {rng.choice(NACHNAMEN)}",
            "stadt": rng.choice(STAEDTE),
            "alter": rng.randint(18, 80),
        }
        for nm in names
    ]
    text = " ".join(
        f"{r['name']} ist {r['alter']} Jahre alt und lebt in {r['stadt']}." for r in records
    )
    prompt = (
        "Wandle die folgenden Angaben in ein JSON-Array von Objekten um, eines pro Person, "
        "in der Reihenfolge der Nennung. Jedes Objekt hat die Schlüssel name, stadt und alter "
        "(alter als Zahl). Antworte ausschließlich mit dem JSON-Array, ohne Codeblock und "
        f"ohne weiteren Text.\n\nText:\n{text}"
    )
    spec = {
        "items": [
            {
                "name": {"type": "str", "value": r["name"]},
                "stadt": {"type": "str", "value": r["stadt"]},
                "alter": {"type": "number", "value": r["alter"]},
            }
            for r in records
        ],
        "order_matters": True,
    }
    return _item(
        item_id,
        "json_liste",
        prompt,
        "json_list",
        spec,
        json.dumps(records, ensure_ascii=False),
        "leicht",
        {"n": n},
    )


_BUILDERS: dict[str, Callable[[random.Random, str], Item]] = {
    "json_schema": _json_schema,
    "csv": _csv,
    "markdown_tabelle": _markdown_tabelle,
    "json_liste": _json_liste,
}


def generate(seed: int, n: int) -> list[Item]:
    """Deterministisch für (seed, n); Subtypen reihum gemischt."""
    items: list[Item] = []
    seen: set[str] = set()
    for i in range(n):
        sub = SUBTYPES[i % len(SUBTYPES)]
        for attempt in range(50):
            rng = random.Random(f"{AREA}/{seed}/{i}/{attempt}")
            item = _BUILDERS[sub](rng, f"{AREA}/{sub}/{seed}-{i}")
            h = item.content_hash()
            if h not in seen:
                seen.add(h)
                break
        else:  # pragma: no cover
            raise RuntimeError(f"Keine eindeutige Aufgabe für {AREA}/{sub}/{seed}-{i}")
        items.append(item)
    return items
