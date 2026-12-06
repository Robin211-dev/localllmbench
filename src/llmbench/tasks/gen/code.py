"""Generator Code: SQL-Abfragen (Scorer `sql_result`) und Regex-Funktionen (Scorer `unit_tests`).

Ground truth first: Die Datenbank bzw. die Referenz-Regex stehen zuerst fest, Zielzeilen und
versteckte Tests werden daraus abgeleitet. Referenz-SQL und Referenz-Regex stammen vom
Generator (nicht vom Modell) und dürfen deshalb direkt mit `sqlite3` bzw. `re` geprüft werden.

Subtypen (abwechselnd): sql, regex.
"""

from __future__ import annotations

import random
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llmbench.tasks.base import Item

AREA = "code"
SUBTYPES = ["sql", "regex"]

# --------------------------------------------------------------------------------------
# SQL
# --------------------------------------------------------------------------------------

VORNAMEN = [
    "Anna", "Ben", "Clara", "David", "Elif", "Felix", "Greta", "Hannes", "Ida", "Jonas",
    "Katja", "Lukas", "Mira", "Niklas", "Olga", "Paul", "Rita", "Sven", "Tina", "Uwe",
]  # fmt: skip
NACHNAMEN = [
    "Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner", "Becker",
    "Hoffmann", "Schäfer", "Koch", "Richter", "Klein", "Wolf", "Neumann", "Schwarz",
]  # fmt: skip
STAEDTE = [
    "Berlin", "Hamburg", "München", "Köln", "Frankfurt", "Stuttgart", "Düsseldorf", "Leipzig",
    "Dresden", "Hannover", "Bremen", "Nürnberg",
]  # fmt: skip
ARTIKEL = [
    ("Schreibtisch", "Möbel"), ("Bürostuhl", "Möbel"), ("Regal", "Möbel"),
    ("Laptop", "Elektronik"), ("Monitor", "Elektronik"), ("Tastatur", "Elektronik"),
    ("Kaffeemaschine", "Haushalt"), ("Wasserkocher", "Haushalt"), ("Toaster", "Haushalt"),
    ("Notizbuch", "Papier"), ("Kalender", "Papier"),
]  # fmt: skip

CREATE_SQL = """CREATE TABLE kunden (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  stadt TEXT,
  seit TEXT NOT NULL
);
CREATE TABLE bestellungen (
  id INTEGER PRIMARY KEY,
  kunde_id INTEGER NOT NULL REFERENCES kunden(id),
  datum TEXT NOT NULL,
  betrag REAL NOT NULL
);
CREATE TABLE artikel (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  kategorie TEXT NOT NULL,
  preis REAL NOT NULL,
  lager INTEGER NOT NULL
);"""

_TABLE_COLS = {
    "kunden": ["id", "name", "stadt", "seit"],
    "bestellungen": ["id", "kunde_id", "datum", "betrag"],
    "artikel": ["id", "name", "kategorie", "preis", "lager"],
}


def _lit(v: Any) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    return repr(v)


@dataclass
class Db:
    tables: dict[str, list[tuple[Any, ...]]]
    schema_sql: str
    conn: sqlite3.Connection

    def query(self, sql: str) -> list[list[Any]]:
        return [list(r) for r in self.conn.execute(sql).fetchall()]


def _iso(rng: random.Random, y0: int, y1: int) -> str:
    return f"{rng.randint(y0, y1)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


def _build_db(rng: random.Random) -> Db:
    n_k = rng.randint(6, 12)
    names: list[str] = []
    while len(names) < n_k:
        nm = f"{rng.choice(VORNAMEN)} {rng.choice(NACHNAMEN)}"
        if nm not in names:
            names.append(nm)
    cities = rng.sample(STAEDTE, rng.randint(3, 5))
    stadt: list[str | None] = [rng.choice(cities) for _ in range(n_k)]
    for i in rng.sample(range(n_k), rng.randint(1, 2)):
        stadt[i] = None
    # mindestens zwei Kunden in einer Stadt
    if len({s for s in stadt if s}) == len([s for s in stadt if s]):
        first = next(s for s in stadt if s)
        j = next(i for i in range(n_k) if stadt[i] is not None and stadt[i] != first)
        stadt[j] = first
    kunden = [(i + 1, names[i], stadt[i], _iso(rng, 2015, 2022)) for i in range(n_k)]
    ohne = rng.randint(1, n_k)  # dieser Kunde bekommt keine Bestellung
    mit = [k for k in range(1, n_k + 1) if k != ohne]
    n_b = rng.randint(10, 20)
    kids = mit + [rng.choice(mit) for _ in range(max(0, n_b - len(mit)))]
    rng.shuffle(kids)
    bestell = [
        (i + 1, kid, _iso(rng, 2023, 2024), rng.randint(500, 50000) / 100)
        for i, kid in enumerate(kids)
    ]
    arts = rng.sample(ARTIKEL, rng.randint(5, 8))
    artikel = [
        (i + 1, nm, kat, rng.randint(300, 120000) / 100, rng.randint(0, 60))
        for i, (nm, kat) in enumerate(arts)
    ]
    tables: dict[str, list[tuple[Any, ...]]] = {
        "kunden": kunden,
        "bestellungen": bestell,
        "artikel": artikel,
    }
    inserts = [
        f"INSERT INTO {t} VALUES ({', '.join(_lit(v) for v in row)});"
        for t, rows in tables.items()
        for row in rows
    ]
    schema = CREATE_SQL + "\n" + "\n".join(inserts) + "\n"
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema)
    return Db(tables, schema, conn)


@dataclass
class SqlTask:
    frage: str
    sql: str
    wrong: str
    cols: str
    ordered: bool
    difficulty: str


def _cities(db: Db) -> list[str]:
    return sorted({r[2] for r in db.tables["kunden"] if r[2] is not None})


def _t_filter(rng: random.Random, db: Db) -> SqlTask:
    st = rng.choice(_cities(db))
    return SqlTask(
        f"Welche Kunden wohnen in {st}? Gib name und seit aus.",
        f"SELECT name, seit FROM kunden WHERE stadt = '{st}'",
        "SELECT name, seit FROM kunden",
        "name, seit",
        False,
        "leicht",
    )


def _t_summe(rng: random.Random, db: Db) -> SqlTask:
    return SqlTask(
        "Wie hoch ist der Gesamtbetrag aller Bestellungen je Kunde? Gib name und die Summe "
        "der Beträge aus. Kunden ohne Bestellung erscheinen nicht im Ergebnis.",
        "SELECT k.name, SUM(b.betrag) FROM kunden k JOIN bestellungen b ON b.kunde_id = k.id "
        "GROUP BY k.id",
        "SELECT k.name, AVG(b.betrag) FROM kunden k JOIN bestellungen b ON b.kunde_id = k.id "
        "GROUP BY k.id",
        "name, summe",
        False,
        "mittel",
    )


def _t_having(rng: random.Random, db: Db) -> SqlTask:
    k = rng.randint(1, 3)
    return SqlTask(
        f"Welche Kunden haben mehr als {k} Bestellung{'en' if k > 1 else ''} aufgegeben? "
        "Gib name und die Anzahl der Bestellungen aus.",
        "SELECT k.name, COUNT(*) FROM kunden k JOIN bestellungen b ON b.kunde_id = k.id "
        f"GROUP BY k.id HAVING COUNT(*) > {k}",
        "SELECT k.name, COUNT(*) FROM kunden k JOIN bestellungen b ON b.kunde_id = k.id "
        f"GROUP BY k.id HAVING COUNT(*) >= {k}",
        "name, anzahl",
        False,
        "mittel",
    )


def _t_top(rng: random.Random, db: Db) -> SqlTask:
    m = rng.randint(2, 5)
    return SqlTask(
        f"Welche {m} Bestellungen haben den höchsten Betrag? Gib id und betrag aus, absteigend "
        "nach betrag, bei gleichem Betrag aufsteigend nach id.",
        f"SELECT id, betrag FROM bestellungen ORDER BY betrag DESC, id ASC LIMIT {m}",
        f"SELECT id, betrag FROM bestellungen ORDER BY betrag ASC, id ASC LIMIT {m}",
        "id, betrag",
        True,
        "leicht",
    )


def _t_unterabfrage(rng: random.Random, db: Db) -> SqlTask:
    return SqlTask(
        "Welche Bestellungen haben einen Betrag über dem Durchschnitt aller Bestellbeträge? "
        "Gib id und betrag aus.",
        "SELECT id, betrag FROM bestellungen WHERE betrag > (SELECT AVG(betrag) FROM bestellungen)",
        "SELECT id, betrag FROM bestellungen WHERE betrag < (SELECT AVG(betrag) FROM bestellungen)",
        "id, betrag",
        False,
        "schwer",
    )


def _t_null(rng: random.Random, db: Db) -> SqlTask:
    return SqlTask(
        "Bei welchen Kunden ist keine Stadt hinterlegt (NULL)? Gib name aus.",
        "SELECT name FROM kunden WHERE stadt IS NULL",
        "SELECT name FROM kunden WHERE stadt = ''",
        "name",
        False,
        "mittel",
    )


def _t_ohne_bestellung(rng: random.Random, db: Db) -> SqlTask:
    return SqlTask(
        "Welche Kunden haben noch keine einzige Bestellung aufgegeben? Gib name aus.",
        "SELECT k.name FROM kunden k LEFT JOIN bestellungen b ON b.kunde_id = k.id "
        "WHERE b.id IS NULL",
        "SELECT DISTINCT k.name FROM kunden k JOIN bestellungen b ON b.kunde_id = k.id",
        "name",
        False,
        "schwer",
    )


def _t_datum(rng: random.Random, db: Db) -> SqlTask:
    dates = sorted(r[2] for r in db.tables["bestellungen"])
    d = dates[rng.randint(len(dates) // 3, 2 * len(dates) // 3)]
    return SqlTask(
        f"Welche Bestellungen wurden ab dem {d} (einschließlich) aufgegeben? Gib id, datum und "
        "betrag aus, aufsteigend nach datum, bei gleichem Datum aufsteigend nach id.",
        f"SELECT id, datum, betrag FROM bestellungen WHERE datum >= '{d}' ORDER BY datum, id",
        f"SELECT id, datum, betrag FROM bestellungen WHERE datum > '{d}' ORDER BY datum, id",
        "id, datum, betrag",
        True,
        "mittel",
    )


def _t_artikel(rng: random.Random, db: Db) -> SqlTask:
    kat = rng.choice(sorted({r[2] for r in db.tables["artikel"]}))
    x = rng.choice([10, 20, 30, 40])
    return SqlTask(
        f"Welche Artikel der Kategorie {kat} haben weniger als {x} Stück auf Lager? "
        "Gib name und lager aus.",
        f"SELECT name, lager FROM artikel WHERE kategorie = '{kat}' AND lager < {x}",
        f"SELECT name, lager FROM artikel WHERE kategorie = '{kat}' OR lager < {x}",
        "name, lager",
        False,
        "leicht",
    )


def _t_stadt_gruppe(rng: random.Random, db: Db) -> SqlTask:
    return SqlTask(
        "In welchen Städten wohnen mindestens 2 Kunden? Gib stadt und die Anzahl der Kunden "
        "aus (Kunden ohne Stadt zählen nicht), absteigend nach Anzahl, bei gleicher Anzahl "
        "aufsteigend nach stadt.",
        "SELECT stadt, COUNT(*) FROM kunden WHERE stadt IS NOT NULL GROUP BY stadt "
        "HAVING COUNT(*) >= 2 ORDER BY COUNT(*) DESC, stadt ASC",
        "SELECT stadt, COUNT(*) FROM kunden WHERE stadt IS NOT NULL GROUP BY stadt "
        "ORDER BY COUNT(*) DESC, stadt ASC",
        "stadt, anzahl",
        True,
        "mittel",
    )


def _t_jahr_stadt(rng: random.Random, db: Db) -> SqlTask:
    st = rng.choice(_cities(db))
    y = rng.choice([2023, 2024])
    return SqlTask(
        f"Welche Kunden aus {st} haben im Jahr {y} mindestens eine Bestellung aufgegeben? "
        "Gib name aus, jeden Namen nur einmal.",
        "SELECT DISTINCT k.name FROM kunden k JOIN bestellungen b ON b.kunde_id = k.id "
        f"WHERE k.stadt = '{st}' AND b.datum >= '{y}-01-01' AND b.datum < '{y + 1}-01-01'",
        "SELECT DISTINCT k.name FROM kunden k JOIN bestellungen b ON b.kunde_id = k.id "
        f"WHERE k.stadt = '{st}'",
        "name",
        False,
        "schwer",
    )


SQL_TEMPLATES: list[Callable[[random.Random, Db], SqlTask]] = [
    _t_filter, _t_summe, _t_having, _t_top, _t_unterabfrage, _t_null, _t_ohne_bestellung,
    _t_datum, _t_artikel, _t_stadt_gruppe, _t_jahr_stadt,
]  # fmt: skip


def _fmt_cell(v: Any) -> str:
    return "NULL" if v is None else str(v)


def _example_rows(db: Db) -> str:
    parts = []
    for t, cols in _TABLE_COLS.items():
        lines = [f"{t}:", "  " + " | ".join(cols)]
        for row in db.tables[t][:3]:
            lines.append("  " + " | ".join(_fmt_cell(v) for v in row))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _same(a: list[list[Any]], b: list[list[Any]], ordered: bool) -> bool:
    if ordered:
        return a == b
    return sorted(map(repr, a)) == sorted(map(repr, b))


def _sql_item(rng: random.Random, item_id: str) -> Item | None:
    db = _build_db(rng)
    task = SQL_TEMPLATES[rng.randrange(len(SQL_TEMPLATES))](rng, db)
    expected = db.query(task.sql)
    wrong = db.query(task.wrong)
    db.conn.close()
    if not expected or _same(expected, wrong, task.ordered):
        return None
    order = (
        "Die Reihenfolge der Zeilen ist relevant und muss der Aufgabe entsprechen."
        if task.ordered
        else "Die Reihenfolge der Zeilen ist egal."
    )
    prompt = (
        "Gegeben ist eine SQLite-Datenbank mit folgendem Schema:\n\n"
        f"```sql\n{CREATE_SQL}\n```\n\n"
        "Beispielzeilen (die ersten drei je Tabelle, es gibt weitere):\n\n"
        f"{_example_rows(db)}\n\n"
        "Hinweise: Datumswerte sind Text im ISO-Format JJJJ-MM-TT. NULL bedeutet, dass keine "
        "Angabe vorliegt.\n\n"
        f"Aufgabe: {task.frage}\n\n"
        f"Die Ergebnisspalten müssen in genau dieser Reihenfolge stehen: {task.cols}. "
        "Die Spaltennamen im Ergebnis sind beliebig. "
        f"{order}\n\n"
        "Antworte mit genau einer SQL-Abfrage in einem ```sql-Codeblock."
    )
    return Item(
        id=item_id,
        area=AREA,
        subtype="sql",
        prompt=prompt,
        scorer="sql_result",
        spec={
            "schema_sql": db.schema_sql,
            "expected_rows": expected,
            "order_matters": task.ordered,
        },
        reference=f"```sql\n{task.sql}\n```",
        difficulty=task.difficulty,
        meta={"perturbed": f"```sql\n{task.wrong}\n```", "template": task.cols},
    )


# --------------------------------------------------------------------------------------
# Regex
# --------------------------------------------------------------------------------------


@dataclass
class Fmt:
    title: str  # Akkusativ-/Prädikatsform: "ist {title}"
    rule: list[str]
    pattern: str
    pos_fixed: list[str]
    pos_gen: Callable[[random.Random], str]
    neg: list[str]
    demo_ok: str
    demo_bad: str
    # extract_all-Variante (optional)
    ext_pattern: str | None = None
    ext_rule: list[str] | None = None
    ext_hit: Callable[[random.Random], str] | None = None
    ext_sentences: list[str] | None = None  # mit {x} für Treffer
    ext_noise: list[str] | None = None


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def _gen_plz(rng: random.Random) -> str:
    return _digits(rng, 5)


def _gen_datum(rng: random.Random) -> str:
    return f"{rng.randint(1, 31):02d}.{rng.randint(1, 12):02d}.{rng.randint(1000, 2999)}"


def _gen_kfz(rng: random.Random) -> str:
    up = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    a = "".join(rng.choice(up) for _ in range(rng.randint(1, 3)))
    b = "".join(rng.choice(up) for _ in range(rng.randint(1, 2)))
    num = str(rng.randint(1, 9)) + _digits(rng, rng.randint(0, 3))
    return f"{a}-{b} {num}{rng.choice(['', '', 'E', 'H'])}"


def _gen_zeit(rng: random.Random) -> str:
    return f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"


def _gen_tel(rng: random.Random) -> str:
    vor = str(rng.randint(1, 9)) + _digits(rng, rng.randint(1, 4))
    num = _digits(rng, rng.randint(4, 9))
    if rng.random() < 0.5:
        return f"0{vor}{rng.choice([' ', '/', '-'])}{num}"
    return f"+49 {vor} {num}"


def _gen_betrag(rng: random.Random) -> str:
    v = rng.choice([rng.randint(0, 999), rng.randint(1000, 999999), rng.randint(10**6, 10**9)])
    return f"{v:,}".replace(",", ".") + f",{rng.randint(0, 99):02d} €"


def _gen_iban(rng: random.Random) -> str:
    return "DE" + _digits(rng, 20)


FORMATS: dict[str, Fmt] = {
    "plz": Fmt(
        title="eine deutsche Postleitzahl",
        rule=["Genau fünf Ziffern (0–9), die erste Ziffer darf auch 0 sein.", "Sonst nichts."],
        pattern=r"\d{5}",
        pos_fixed=["00000", "01067", "10115", "99999", "80331"],
        pos_gen=_gen_plz,
        neg=[
            "1234",
            "123456",
            "12 345",
            "1234a",
            "D-12345",
            "12345 Berlin",
            "a12345",
            "12.345",
            "-1234",
            "",
            " 12345",
            "12345 ",
        ],  # fmt: skip
        demo_ok="50667",
        demo_bad="5066",
        ext_pattern=r"(?<!\d)\d{5}(?!\d)",
        ext_rule=[
            "Eine Fundstelle sind genau fünf Ziffern (0–9) in Folge, unmittelbar vor und "
            "nach denen keine weitere Ziffer steht.",
            "Andere Zeichen (Buchstaben, Leerzeichen, Satzzeichen) direkt davor oder danach "
            "sind erlaubt.",
        ],
        ext_hit=_gen_plz,
        ext_sentences=[
            "Das Paket geht nach {x} Hamburg.",
            "Absender: Musterweg 4, {x} Leipzig.",
            "Die Postleitzahl lautet {x}.",
            "Bitte liefern an {x} München und {x} Köln.",
            "Wohnort ({x}) bitte prüfen.",
        ],
        ext_noise=[
            "Die Artikelnummer ist 123456.",
            "Rufen Sie 0301234567 an.",
            "Im Jahr 2024 gab es 1234 Fälle.",
            "Die Summe beträgt 12345678 Cent.",
            "Es kamen 99 Gäste.",
        ],
    ),
    "datum": Fmt(
        title="ein Datum im Format TT.MM.JJJJ",
        rule=[
            "Aufbau: Tag, Punkt, Monat, Punkt, Jahr, ohne weitere Zeichen.",
            "Tag: zweistellig, 01 bis 31. Monat: zweistellig, 01 bis 12. Jahr: genau vier Ziffern.",
            "Es wird nur das Format geprüft, nicht der Kalender (31.02.2020 ist also gültig).",
        ],
        pattern=r"(?:0[1-9]|[12]\d|3[01])\.(?:0[1-9]|1[0-2])\.\d{4}",
        pos_fixed=["01.01.2000", "31.12.1999", "31.02.2020", "29.02.2023", "15.06.0000"],
        pos_gen=_gen_datum,
        neg=[
            "1.1.2020",
            "32.01.2020",
            "00.05.2021",
            "15.13.2021",
            "15.00.2021",
            "15-05-2021",
            "2021-05-15",
            "15.05.21",
            "15.05.20211",
            "115.05.2021",
            "15.05.2021 ",
            "Am 15.05.2021",
            "31.4.2020",
            "",
        ],  # fmt: skip
        demo_ok="24.12.2023",
        demo_bad="24.12.23",
    ),
    "kfz": Fmt(
        title="ein Kfz-Kennzeichen (vereinfachte Regel)",
        rule=[
            "Aufbau: Unterscheidungszeichen, Bindestrich, Erkennungsbuchstaben, ein "
            "Leerzeichen, Zahl, optional ein Suffix.",
            "Unterscheidungszeichen: 1 bis 3 Großbuchstaben A–Z (keine Umlaute).",
            "Erkennungsbuchstaben: 1 bis 2 Großbuchstaben A–Z.",
            "Zahl: 1 bis 4 Ziffern, die erste Ziffer ist nicht 0.",
            "Suffix: optional genau ein „E“ oder „H“ direkt hinter der Zahl.",
        ],
        pattern=r"[A-Z]{1,3}-[A-Z]{1,2} [1-9]\d{0,3}[EH]?",
        pos_fixed=["B-AB 1", "M-XY 1234", "HH-K 99E", "MOL-AB 7H", "S-T 1000", "KA-ZZ 9999"],
        pos_gen=_gen_kfz,
        neg=[
            "B-AB 0123",
            "b-ab 123",
            "B AB 123",
            "B-ABC 123",
            "BERL-AB 12",
            "B-AB 12345",
            "B-AB 12X",
            "B-AB123",
            "B-A1 12",
            "B-AB 12EH",
            "Ä-AB 12",
            "B--AB 12",
            "-AB 12",
            "B-AB 0",
            "x B-AB 12",
            "B-AB 12 ",
        ],  # fmt: skip
        demo_ok="DD-AB 42",
        demo_bad="DD-AB 042",
    ),
    "uhrzeit": Fmt(
        title="eine Uhrzeit im 24-Stunden-Format HH:MM",
        rule=[
            "Aufbau: Stunde, Doppelpunkt, Minute, ohne weitere Zeichen.",
            "Stunde: zweistellig, 00 bis 23. Minute: zweistellig, 00 bis 59.",
        ],
        pattern=r"(?:[01]\d|2[0-3]):[0-5]\d",
        pos_fixed=["00:00", "23:59", "09:05", "12:30", "19:45"],
        pos_gen=_gen_zeit,
        neg=[
            "24:00",
            "12:60",
            "7:30",
            "12:5",
            "12.30",
            "1230",
            "12:300",
            "123:45",
            "12:30:00",
            "12:30 Uhr",
            " 12:30",
            "-12:30",
            "ab:cd",
            "",
        ],  # fmt: skip
        demo_ok="08:15",
        demo_bad="8:15",
        ext_pattern=r"(?<!\d)(?:[01]\d|2[0-3]):[0-5]\d(?!\d)",
        ext_rule=[
            "Eine Fundstelle hat den Aufbau HH:MM mit zweistelliger Stunde 00 bis 23, Doppelpunkt "
            "und zweistelliger Minute 00 bis 59.",
            "Unmittelbar vor und nach der Fundstelle darf keine weitere Ziffer stehen; andere "
            "Zeichen sind erlaubt.",
        ],
        ext_hit=_gen_zeit,
        ext_sentences=[
            "Der Zug fährt um {x} Uhr ab.",
            "Öffnungszeit: {x}-{x}.",
            "Treffpunkt {x}, Ende gegen {x}.",
            "Die Besprechung beginnt um {x}.",
        ],
        ext_noise=[
            "Das Spiel endete 3:1.",
            "Der Wecker klingelt um 7:30.",
            "Ungültig sind 24:15 und 12:60.",
            "Die Kennung lautet 123:456.",
            "Version 1.2.3 ist erschienen.",
        ],
    ),
    "telefon": Fmt(
        title="eine deutsche Telefonnummer (vereinfachte Regel)",
        rule=[
            "Es gibt zwei erlaubte Formen.",
            "National: „0“, dann eine Ziffer 1–9, dann 1 bis 4 weitere Ziffern (Vorwahl), dann "
            "genau ein Trennzeichen aus Leerzeichen, „/“ oder „-“, dann 4 bis 9 Ziffern "
            "(Rufnummer).",
            "International: „+49“, ein Leerzeichen, eine Ziffer 1–9, dann 1 bis 4 weitere Ziffern "
            "(Vorwahl ohne führende 0), ein Leerzeichen, dann 4 bis 9 Ziffern (Rufnummer).",
            "Weitere Zeichen sind nicht erlaubt.",
        ],
        pattern=r"(?:0[1-9]\d{1,4}[ /-]|\+49 [1-9]\d{1,4} )\d{4,9}",
        pos_fixed=["030 1234567", "0711/123456", "+49 30 1234567", "08031-12345", "040 0000"],
        pos_gen=_gen_tel,
        neg=[
            "0301234567",
            "030  1234567",
            "030 123",
            "030 1234567890",
            "00 30 1234567",
            "+49 030 1234567",
            "+4930 1234567",
            "+49 30-1234567",
            "(030) 1234567",
            "030 12345a7",
            "030/ 1234567",
            "+49 30 1234567 ",
            "Tel 030 1234567",
            "+49 30 12345678901",
            "030 1234567x",
            "",
        ],  # fmt: skip
        demo_ok="089 123456",
        demo_bad="089123456",
    ),
    "betrag": Fmt(
        title="ein Geldbetrag im Format „1.234,56 €“",
        rule=[
            "Aufbau: Ganzzahlteil, Komma, genau zwei Nachkommastellen, genau ein Leerzeichen, "
            "das Zeichen „€“.",
            "Ganzzahlteil: entweder genau „0“ oder 1 bis 3 Ziffern mit erster Ziffer 1–9, "
            "gefolgt von beliebig vielen Tausendergruppen aus je einem Punkt und genau drei "
            "Ziffern (z. B. 1.234.567).",
            "Kein Vorzeichen, keine weiteren Zeichen.",
        ],
        pattern=r"(?:0|[1-9]\d{0,2}(?:\.\d{3})*),\d{2} €",
        pos_fixed=["0,00 €", "0,99 €", "1.000,00 €", "999,99 €", "1.234.567,89 €", "5,50 €"],
        pos_gen=_gen_betrag,
        neg=[
            "1234,56 €",
            "1.23,56 €",
            "1.234,5 €",
            "1.234,56€",
            "1.234,56  €",
            "1,234.56 €",
            "01,50 €",
            "1.234,567 €",
            "1.234 €",
            "-1,50 €",
            "1.234,56 EUR",
            "1.234,56 € ",
            "abc 5,00 €",
            "1.234.5678,00 €",
            "",
        ],  # fmt: skip
        demo_ok="12,90 €",
        demo_bad="12,9 €",
    ),
    "iban": Fmt(
        title="eine deutsche IBAN (nur Format)",
        rule=[
            "Aufbau: die Buchstaben „DE“ (Großbuchstaben), danach genau 20 Ziffern (0–9).",
            "Keine Leerzeichen oder sonstigen Zeichen. Eine Prüfsumme wird nicht berechnet.",
        ],
        pattern=r"DE\d{20}",
        pos_fixed=["DE89370400440532013000", "DE00000000000000000000", "DE99999999999999999999"],
        pos_gen=_gen_iban,
        neg=[
            "de89370400440532013000",
            "DE8937040044053201300",
            "DE893704004405320130000",
            "DE89 3704 0044 0532 0130 00",
            "AT611904300234573201",
            "DE8937040044053201300A",
            "DEAB370400440532013000",
            " DE89370400440532013000",
            "DE89370400440532013000 ",
            "IBAN: DE89370400440532013000",
            "DE89370400440532013000x",
            "",
        ],  # fmt: skip
        demo_ok="DE12500105170648489890",
        demo_bad="DE1250010517064848989",
    ),
}

_ENV_HINT = "Verwende nur die Standardbibliothek (`re`)."
_CODE_HINT = "Antworte mit dem vollständigen Code in einem ```python-Codeblock."


def _pick_tests(rng: random.Random, f: Fmt) -> tuple[list[str], list[str]]:
    ref = re.compile(f.pattern)
    for s in f.pos_fixed + [f.demo_ok]:
        assert ref.fullmatch(s), (f.title, s)
    for s in f.neg + [f.demo_bad]:
        assert not ref.fullmatch(s), (f.title, s)
    n_pos = rng.randint(6, 10)
    pos: list[str] = rng.sample(f.pos_fixed, min(3, len(f.pos_fixed)))
    while len(pos) < n_pos:
        s = f.pos_gen(rng)
        if s not in pos and s != f.demo_ok:
            assert ref.fullmatch(s), (f.title, s)
            pos.append(s)
    near = [s for s in f.neg if ref.search(s)]
    far = [s for s in f.neg if not ref.search(s)]
    n_neg = rng.randint(6, 10)
    n_near = min(len(near), rng.randint(3, 5))
    n_far = min(len(far), n_neg - n_near)
    n_near = min(len(near), n_neg - n_far)
    neg = rng.sample(near, n_near) + rng.sample(far, n_far)
    rng.shuffle(pos)
    rng.shuffle(neg)
    return pos, neg


def _regex_code(pattern: str, mode: str) -> str:
    if mode == "is_valid":
        return (
            "import re\n\n"
            f"_RE = re.compile({pattern!r})\n\n\n"
            "def is_valid(s: str) -> bool:\n"
            "    return _RE.fullmatch(s) is not None\n"
        )
    return (
        "import re\n\n"
        f"_RE = re.compile({pattern!r})\n\n\n"
        "def extract_all(text: str) -> list[str]:\n"
        "    return _RE.findall(text)\n"
    )


def _regex_item(rng: random.Random, item_id: str) -> Item:
    name = rng.choice(sorted(FORMATS))
    f = FORMATS[name]
    mode = "extract_all" if f.ext_pattern and rng.random() < 0.5 else "is_valid"
    if mode == "is_valid":
        pos, neg = _pick_tests(rng, f)
        tests = "import solution\n\n"
        for i, s in enumerate(pos):
            tests += (
                f"def test_treffer_{i}():\n    assert bool(solution.is_valid({s!r})) is True\n\n"
            )
        for i, s in enumerate(neg):
            call = f"bool(solution.is_valid({s!r}))"
            tests += f"def test_nichttreffer_{i}():\n    assert {call} is False\n\n"
        examples = f"Beispiele: „{f.demo_ok}“ ist gültig, „{f.demo_bad}“ ist nicht gültig."
        prompt = (
            f"Schreibe eine Python-Funktion `is_valid(s: str) -> bool`, die genau dann `True` "
            f"liefert, wenn der gesamte String `s` {f.title} ist.\n\n"
            "Regel (vollständig):\n" + "\n".join(f"- {r}" for r in f.rule) + f"\n\n{examples}\n\n"
            f"{_ENV_HINT} {_CODE_HINT}"
        )
        ref_code = _regex_code(f.pattern, mode)
        diff = "mittel"
        pattern = f.pattern
    else:
        assert f.ext_pattern and f.ext_hit and f.ext_sentences and f.ext_noise and f.ext_rule
        ref = re.compile(f.ext_pattern)
        hit = f.ext_hit
        texts: list[str] = []
        n_texts = rng.randint(6, 8)
        for t in range(n_texts):
            k = rng.randint(0, 2) if t % 4 == 3 else rng.randint(1, 2)
            parts = []
            for _ in range(k):
                sent = rng.choice(f.ext_sentences)
                parts.append(re.sub(r"\{x\}", lambda _m: hit(rng), sent))
            for _ in range(rng.randint(1, 2)):
                parts.append(rng.choice(f.ext_noise))
            rng.shuffle(parts)
            texts.append(" ".join(parts))
        expected = [ref.findall(t) for t in texts]
        if not any(expected):
            texts.append(f.ext_sentences[0].format(x=hit(rng)))
            expected.append(ref.findall(texts[-1]))
        tests = "import solution\n\n"
        for k, (txt, e) in enumerate(zip(texts, expected, strict=True)):
            tests += f"def test_text_{k}():\n    assert solution.extract_all({txt!r}) == {e!r}\n\n"
        prompt = (
            "Schreibe eine Python-Funktion `extract_all(text: str) -> list[str]`, die aus einem "
            f"Text alle Vorkommen von {f.title.replace('eine ', 'einer ', 1)} findet und als "
            "Liste von Strings in der Reihenfolge des Auftretens zurückgibt (Wiederholungen "
            "bleiben erhalten, bei keinem Treffer eine leere Liste).\n\n"
            "Regel (vollständig):\n" + "\n".join(f"- {r}" for r in f.ext_rule) + "\n\n"
            f"{_ENV_HINT} {_CODE_HINT}"
        )
        ref_code = _regex_code(f.ext_pattern, mode)
        diff = "schwer"
        pattern = f.ext_pattern
    return Item(
        id=item_id,
        area=AREA,
        subtype="regex",
        prompt=prompt,
        scorer="unit_tests",
        spec={"tests": tests, "entrypoint": mode, "timeout_s": 10},
        reference=f"```python\n{ref_code}```",
        difficulty=diff,
        meta={"format": name, "mode": mode, "pattern": pattern},
    )


# --------------------------------------------------------------------------------------


def generate(seed: int, n: int) -> list[Item]:
    """Deterministisch für (seed, n); Subtypen abwechselnd (sql, regex, sql, ...)."""
    items: list[Item] = []
    seen: set[str] = set()
    for i in range(n):
        sub = SUBTYPES[i % len(SUBTYPES)]
        item_id = f"{AREA}/{sub}/{seed}-{i}"
        for attempt in range(200):
            rng = random.Random(f"{AREA}/{seed}/{i}/{attempt}")
            item = _sql_item(rng, item_id) if sub == "sql" else _regex_item(rng, item_id)
            if item is None:
                continue
            h = item.content_hash()
            if h not in seen:
                seen.add(h)
                break
        else:  # pragma: no cover
            raise RuntimeError(f"Keine gültige Aufgabe für {item_id}")
        items.append(item)
    return items
