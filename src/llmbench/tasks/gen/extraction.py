"""Generator Extraktion (ground truth first): Fließtext mit Störinformationen -> JSON.

Scorer: `json_fields` (Feldtypen str, number mit abs_tol 0.01, date).
Subtypen: rechnung, bestellung, arbeitsvertrag, arztbrief. Erst werden die Zielwerte
gezogen, dann wird daraus der Text gebaut (deutsche Zahlen, gemischte Datumsformate,
Störinformationen wie zweites Datum, Telefonnummer, anderer Betrag).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

from llmbench.tasks.base import Item

AREA = "extraction"
SUBTYPES = ["rechnung", "bestellung", "arbeitsvertrag", "arztbrief"]

VORNAMEN = [
    "Anna", "Ben", "Clara", "David", "Elif", "Felix", "Greta", "Hannes", "Ida", "Jonas",
    "Katja", "Lukas", "Mira", "Niklas", "Olga", "Paul", "Rita", "Samir", "Tamara", "Uwe",
    "Vera", "Walter", "Xenia", "Yusuf", "Zora", "Armin", "Birgit", "Cem", "Dora", "Emil",
    "Franka", "Gero",
]  # fmt: skip
NACHNAMEN = [
    "Albers", "Brandt", "Czerny", "Dietrich", "Engel", "Fischbach", "Gärtner", "Hellwig",
    "Imhof", "Jansen", "Kessler", "Lindner", "Maurer", "Nowak", "Ostermann", "Pfeiffer",
    "Quast", "Rademacher", "Sommer", "Thiele", "Ullmann", "Vogel", "Wendt", "Yildiz",
    "Zimmer", "Ahrens", "Bergmann", "Conrad", "Demir", "Ebert", "Falk", "Grotjahn",
]  # fmt: skip
FIRMEN = [
    "Nordlicht Haustechnik GmbH", "Brandt & Söhne Metallbau", "Kleeblatt Gartenservice",
    "Hansa Bürobedarf GmbH", "Alpenblick Catering", "Tannenhof Möbelwerkstätten",
    "Rheinwerk Logistik AG", "Sonnenfeld Solartechnik", "Eulenspiegel Verlag",
    "Mühlbach Elektrotechnik", "Küstenwind Spedition", "Lindenau Druckerei GmbH",
    "Funkenflug IT-Service", "Bergquell Getränkehandel", "Weidenhain Steuerberatung",
    "Morgenrot Bäckerei KG", "Silberstreif Reinigungsdienst", "Falkenstein Maschinenbau",
    "Wiesengrund Naturkost", "Kupferdach Bauunternehmen", "Heidekraut Reisen GmbH",
    "Ostwind Fahrradhandel", "Lerchenberg Software GmbH", "Steinfurt Sanitärtechnik",
]  # fmt: skip
STAEDTE = [
    "Kassel", "Rostock", "Freiburg", "Bamberg", "Trier", "Jena", "Lübeck", "Ulm",
    "Osnabrück", "Cottbus", "Regensburg", "Heilbronn",
]  # fmt: skip
ARTIKEL = [
    "Schreibtischlampe", "Bürostuhl", "Tastatur", "Monitorständer", "Kaffeemaschine",
    "Aktenordner", "Thermoskanne", "Notizbuch", "Webcam", "Headset", "Druckerpapier",
    "Gartenschlauch", "Werkzeugkoffer", "Regenschirm",
]  # fmt: skip
DIAGNOSEN = [
    "Hypertonie", "Diabetes mellitus Typ 2", "Asthma bronchiale", "Migräne",
    "Bandscheibenvorfall", "Gastritis", "Hypothyreose", "Sprunggelenksdistorsion",
    "Bronchitis", "Eisenmangelanämie", "Kniegelenksarthrose", "Nierenbeckenentzündung",
]  # fmt: skip
# Diagnose -> plausible Therapie (Medikament mit Dosierung als Text)
THERAPIE = {
    "Hypertonie": "Ramipril 5 mg einmal täglich",
    "Diabetes mellitus Typ 2": "Metformin 1.000 mg zweimal täglich",
    "Asthma bronchiale": "Salbutamol-Spray bei Bedarf (100 µg pro Hub)",
    "Migräne": "Ibuprofen 400 mg bei Bedarf",
    "Bandscheibenvorfall": "Ibuprofen 600 mg dreimal täglich über 7 Tage",
    "Gastritis": "Pantoprazol 40 mg einmal täglich",
    "Hypothyreose": "L-Thyroxin 75 µg einmal täglich",
    "Sprunggelenksdistorsion": "Ibuprofen 400 mg dreimal täglich über 5 Tage",
    "Bronchitis": "Acetylcystein 600 mg einmal täglich",
    "Eisenmangelanämie": "Eisen(II)-sulfat 100 mg einmal täglich",
    "Kniegelenksarthrose": "Diclofenac 50 mg zweimal täglich",
    "Nierenbeckenentzündung": "Ciprofloxacin 500 mg zweimal täglich über 7 Tage",
}
MONATE = [
    "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
    "Oktober", "November", "Dezember",
]  # fmt: skip

ARZTNAMEN = NACHNAMEN


def _money(cents: int) -> str:
    euros, c = divmod(cents, 100)
    return f"{euros:,}".replace(",", ".") + f",{c:02d}"


def _num_de(value: float) -> str:
    return str(value).replace(".", ",")


def _date_text(d: date, rng: random.Random) -> str:
    if rng.random() < 0.5:
        return f"{d.day}. {MONATE[d.month - 1]} {d.year}"
    return d.strftime("%d.%m.%Y")


def _rand_date(rng: random.Random, start: date, span: int) -> date:
    return start + timedelta(days=rng.randrange(span))


def _phone(rng: random.Random) -> str:
    return f"0{rng.randint(30, 89)}{rng.randint(1, 9)} {rng.randint(100000, 999999)}"


def _person(rng: random.Random) -> str:
    return f"{rng.choice(VORNAMEN)} {rng.choice(NACHNAMEN)}"


def _field(kind: str, value: Any) -> dict[str, Any]:
    f: dict[str, Any] = {"type": kind, "value": value}
    if kind == "number":
        f["abs_tol"] = 0.01
    return f


def _build(
    item_id: str,
    subtype: str,
    text: str,
    hints: str,
    spec_fields: dict[str, dict[str, Any]],
    answer: dict[str, Any],
    difficulty: str,
    meta: dict[str, Any],
) -> Item:
    keys = ", ".join(answer)
    prompt = (
        "Lies den folgenden Text und extrahiere die gefragten Angaben.\n\n"
        f"Text:\n{text}\n\n"
        f"Antworte ausschließlich mit einem JSON-Objekt mit den Schlüsseln {keys}. {hints}"
    )
    return Item(
        id=item_id,
        area=AREA,
        subtype=subtype,
        prompt=prompt,
        scorer="json_fields",
        spec={"fields": spec_fields},
        reference=json.dumps(answer, ensure_ascii=False),
        difficulty=difficulty,
        meta=meta,
    )


_HINT_FULL = (
    "Beträge als Zahl mit Punkt als Dezimaltrennzeichen (ohne Währungszeichen), "
    "Daten im Format TT.MM.JJJJ, alle anderen Angaben als Text."
)


def _rechnung(rng: random.Random, item_id: str) -> Item:
    firma = rng.choice(FIRMEN)
    d = _rand_date(rng, date(2025, 1, 1), 700)
    nr = f"RE-{d.year}-{rng.randint(100, 9999):04d}"
    netto = rng.randint(5000, 900000)
    rate = rng.choice([7, 19])
    brutto = netto + (netto * rate + 50) // 100
    faellig = d + timedelta(days=rng.choice([14, 21, 30]))
    skonto = brutto * 2 // 100
    tel = _phone(rng)
    if rng.random() < 0.5:
        text = (
            f"Die {firma} hat am {_date_text(d, rng)} die Rechnung {nr} ausgestellt. "
            f"Der Nettobetrag beträgt {_money(netto)} €, hinzu kommt Mehrwertsteuer von "
            f"{rate} %, sodass sich ein Rechnungsbetrag von {_money(brutto)} € ergibt. "
            f"Zahlbar ist der Betrag bis zum {_date_text(faellig, rng)}. Bei Zahlung "
            f"innerhalb von 10 Tagen gewähren wir 2 % Skonto ({_money(skonto)} €). "
            f"Rückfragen richten Sie bitte an Tel. {tel}."
        )
    else:
        text = (
            f"Rechnung {nr} der {firma}: Rechnungsdatum ist der {_date_text(d, rng)}. "
            f"Netto {_money(netto)} €, MwSt. {rate} %, Brutto {_money(brutto)} €. "
            f"Wir bitten um Überweisung bis spätestens {_date_text(faellig, rng)} und "
            f"stehen unter {tel} für Fragen zur Verfügung. Bei Zahlung in den ersten "
            f"10 Tagen sparen Sie {_money(skonto)} €."
        )
    answer = {
        "rechnungsnummer": nr,
        "datum": d.strftime("%d.%m.%Y"),
        "netto": netto / 100,
        "mwst_satz": rate,
        "brutto": brutto / 100,
        "firma": firma,
    }
    fields = {
        "rechnungsnummer": _field("str", nr),
        "datum": _field("date", d.isoformat()),
        "netto": _field("number", netto / 100),
        "mwst_satz": _field("number", rate),
        "brutto": _field("number", brutto / 100),
        "firma": _field("str", firma),
    }
    hints = _HINT_FULL + " Der MwSt-Satz ist die Prozentzahl ohne Prozentzeichen."
    return _build(item_id, "rechnung", text, hints, fields, answer, "mittel", {})


def _bestellung(rng: random.Random, item_id: str) -> Item:
    kunde = _person(rng)
    stadt = rng.choice(STAEDTE)
    bd = _rand_date(rng, date(2025, 1, 1), 700)
    ld = bd + timedelta(days=rng.randint(2, 12))
    positions = []
    for art in rng.sample(ARTIKEL, rng.randint(2, 4)):
        positions.append((rng.randint(1, 6), art, rng.randint(30, 1800) * 5))
    anzahl = sum(q for q, _, _ in positions)
    gesamt = sum(q * p for q, _, p in positions)
    teile = [f"{q} Stück {art} zu je {_money(p)} €" for q, art, p in positions]
    liste = ", ".join(teile[:-1]) + " und " + teile[-1]
    text = (
        f"{kunde} aus {stadt} (Kundennummer {rng.randint(10000, 99999)}, Tel. {_phone(rng)}) "
        f"hat am {_date_text(bd, rng)} bestellt: {liste}. Die Lieferung erfolgt "
        f"voraussichtlich am {_date_text(ld, rng)}. Der Versand ist kostenlos."
    )
    answer = {
        "kunde": kunde,
        "artikel_anzahl": anzahl,
        "lieferdatum": ld.strftime("%d.%m.%Y"),
        "gesamtpreis": gesamt / 100,
    }
    fields = {
        "kunde": _field("str", kunde),
        "artikel_anzahl": _field("number", anzahl),
        "lieferdatum": _field("date", ld.isoformat()),
        "gesamtpreis": _field("number", gesamt / 100),
    }
    hints = (
        "artikel_anzahl ist die Gesamtstückzahl, gesamtpreis die Summe aller Positionen "
        "als Zahl mit Punkt als Dezimaltrennzeichen (ohne Währungszeichen), "
        "lieferdatum im Format TT.MM.JJJJ."
    )
    return _build(item_id, "bestellung", text, hints, fields, answer, "schwer", {})


def _arbeitsvertrag(rng: random.Random, item_id: str) -> Item:
    name = _person(rng)
    firma = rng.choice(FIRMEN)
    beginn = _rand_date(rng, date(2026, 1, 1), 400)
    signed = beginn - timedelta(days=rng.randint(10, 60))
    stunden = rng.choice([20.0, 25.0, 30.0, 35.0, 38.0, 38.5, 39.0, 40.0])
    gehalt = rng.randint(24, 85) * 100 * 100 + rng.choice([0, 0, 5000])
    urlaub = rng.randint(24, 30)
    text = (
        f"Zwischen der {firma} und {name} wird folgender Arbeitsvertrag geschlossen. "
        f"Das Arbeitsverhältnis beginnt am {_date_text(beginn, rng)}. Die regelmäßige "
        f"Arbeitszeit beträgt {_num_de(stunden)} Stunden pro Woche. Als Vergütung wird ein "
        f"Bruttomonatsgehalt von {_money(gehalt)} € vereinbart. Der Urlaubsanspruch "
        f"beträgt {urlaub} Arbeitstage pro Kalenderjahr. Die Probezeit dauert 6 Monate, "
        f"die Kündigungsfrist beträgt in dieser Zeit 2 Wochen. Unterzeichnet wurde der "
        f"Vertrag am {_date_text(signed, rng)} in {rng.choice(STAEDTE)}."
    )
    answer = {
        "name": name,
        "beginn": beginn.strftime("%d.%m.%Y"),
        "wochenstunden": stunden,
        "monatsgehalt_brutto": gehalt / 100,
        "urlaubstage": urlaub,
    }
    fields = {
        "name": _field("str", name),
        "beginn": _field("date", beginn.isoformat()),
        "wochenstunden": _field("number", stunden),
        "monatsgehalt_brutto": _field("number", gehalt / 100),
        "urlaubstage": _field("number", urlaub),
    }
    hints = (
        "name ist der vollständige Name der eingestellten Person. "
        "Das Gehalt als Zahl mit Punkt als Dezimaltrennzeichen (ohne Währungszeichen), "
        "den Beginn im Format TT.MM.JJJJ."
    )
    return _build(item_id, "arbeitsvertrag", text, hints, fields, answer, "mittel", {})


def _arztbrief(rng: random.Random, item_id: str) -> Item:
    name = _person(rng)
    gb = _rand_date(rng, date(1940, 1, 1), 365 * 65)
    aufnahme = _rand_date(rng, date(2026, 1, 1), 300)
    folge = aufnahme + timedelta(days=rng.randint(7, 90))
    diag, vor = rng.sample(DIAGNOSEN, 2)
    med = THERAPIE[diag]
    text = (
        f"Sehr geehrte Kolleginnen und Kollegen, wir berichten über unseren Patienten "
        f"{name}, geboren am {_date_text(gb, rng)}, der sich am {_date_text(aufnahme, rng)} "
        f"in unserer Praxis vorstellte. Anamnestisch ist {vor} bekannt. Als aktuelle "
        f"Diagnose wurde {diag} gestellt. Wir begannen eine Therapie mit {med}. "
        f"Zur Kontrolle bitten wir um Wiedervorstellung am {_date_text(folge, rng)}. "
        f"Rückfragen unter Tel. {_phone(rng)}. Mit freundlichen Grüßen, Dr. {rng.choice(ARZTNAMEN)}"
    )
    answer = {
        "patient": name,
        "geburtsdatum": gb.strftime("%d.%m.%Y"),
        "diagnose": diag,
        "folgetermin": folge.strftime("%d.%m.%Y"),
    }
    fields = {
        "patient": _field("str", name),
        "geburtsdatum": _field("date", gb.isoformat()),
        "diagnose": _field("str", diag),
        "folgetermin": _field("date", folge.isoformat()),
    }
    hints = (
        "diagnose ist die aktuell gestellte Diagnose (nicht die Vorerkrankung), "
        "Daten im Format TT.MM.JJJJ."
    )
    return _build(item_id, "arztbrief", text, hints, fields, answer, "leicht", {})


_BUILDERS: dict[str, Callable[[random.Random, str], Item]] = {
    "rechnung": _rechnung,
    "bestellung": _bestellung,
    "arbeitsvertrag": _arbeitsvertrag,
    "arztbrief": _arztbrief,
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
