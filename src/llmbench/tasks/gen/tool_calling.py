"""Generator Tool-Calling (ground truth first, ein Turn, Scorer `tool_ast`).

Subtypen (reihum): ein_tool, auswahl, parallel, kein_tool, argumente_umrechnen.
Erst werden Tool und Argumente gezogen, dann der deutsche Anfragetext. Optionale Parameter
werden nur erwartet, wenn der Text sie nennt. Texte enthalten nie den Toolnamen.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

from llmbench.tasks.base import Item

AREA = "tool_calling"
SUBTYPES = ["ein_tool", "auswahl", "parallel", "kein_tool", "argumente_umrechnen"]
HINT = "Nutze die verfügbaren Werkzeuge, wenn nötig."

CITIES = [
    "Berlin", "Hamburg", "München", "Köln", "Leipzig", "Dresden", "Stuttgart", "Düsseldorf",
    "Nürnberg", "Bremen", "Hannover", "Frankfurt", "Wien", "Zürich", "Graz", "Bern", "Rostock",
    "Kiel",
]  # fmt: skip
NAMEN = ["Anna", "Ben", "Clara", "David", "Elif", "Felix", "Greta", "Hannes", "Ida", "Jonas"]
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
WAEHRUNGEN = [
    ("Euro", "EUR"), ("US-Dollar", "USD"), ("Schweizer Franken", "CHF"),
    ("britische Pfund", "GBP"), ("Yen", "JPY"), ("schwedische Kronen", "SEK"),
]  # fmt: skip
ZAHLWORTE = {
    10: "zehn", 20: "zwanzig", 30: "dreißig", 40: "vierzig", 50: "fünfzig", 60: "sechzig",
    70: "siebzig", 80: "achtzig", 90: "neunzig", 100: "hundert", 200: "zweihundert",
    500: "fünfhundert", 1000: "tausend",
}  # fmt: skip
TAGWORTE = {2: "zwei", 3: "drei", 4: "vier", 5: "fünf", 6: "sechs", 7: "sieben"}
STUNDENWORTE = {
    3: "drei", 4: "vier", 5: "fünf", 6: "sechs", 7: "sieben", 8: "acht", 9: "neun",
    10: "zehn", 11: "elf",
}  # fmt: skip
BETREFFE = [
    "Terminbestätigung", "Rechnung März", "Frage zum Angebot", "Einladung zur Feier",
    "Urlaubsvertretung", "Rückruf erbeten",
]  # fmt: skip
TEXTE = [
    "Ich komme etwas später.", "Bitte schick mir die Unterlagen.",
    "Danke für die schnelle Hilfe.", "Der Termin ist bestätigt.", "Wir treffen uns um acht.",
]  # fmt: skip
UEBERSETZUNG = [
    "Guten Morgen", "Wo ist der Bahnhof?", "Ich hätte gern einen Kaffee.",
    "Vielen Dank für Ihre Hilfe.", "Wie viel kostet das?", "Das Essen war ausgezeichnet.",
]  # fmt: skip
SPRACHEN = [
    ("en", "Englische"),
    ("fr", "Französische"),
    ("es", "Spanische"),
    ("it", "Italienische"),
]
TERMINE = ["Zahnarzt", "Teamsitzung", "Geburtstag von Oma", "Yoga-Kurs", "Elternabend", "Werkstatt"]
NOTIZEN = [
    ("Einkaufsliste", "Milch, Brot und Äpfel"), ("Idee", "Fotobuch für den Urlaub erstellen"),
    ("Passwort-Hinweis", "Router-Passwort steht im Ordner"), ("Geschenk", "Buch für Mama kaufen"),
    ("Wochenplan", "Montag Sport, Mittwoch Chor"),
]  # fmt: skip
PRODUKTE = [
    "Wanderrucksack", "Bluetooth-Kopfhörer", "Kaffeemühle", "Regenjacke", "Schreibtischlampe",
    "Laufschuhe",
]  # fmt: skip
LABELS = ["Nudeln", "Wäsche", "Pizza", "Tee", "Pause", "Training"]
MODI = [
    ("auto", "mit dem Auto"), ("fahrrad", "mit dem Fahrrad"), ("zu_fuss", "zu Fuß"),
    ("bahn", "mit der Bahn"),
]  # fmt: skip


def _tool(
    name: str, desc: str, props: dict[str, tuple[Any, ...]], required: list[str]
) -> dict[str, Any]:
    """Ollama-Tool-Schema; props: Name -> (Typ, Beschreibung[, enum])."""
    properties: dict[str, Any] = {}
    for key, spec in props.items():
        p: dict[str, Any] = {"type": spec[0], "description": spec[1]}
        if len(spec) > 2:
            p["enum"] = list(spec[2])
        properties[key] = p
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_CATALOG = [
    _tool(
        "get_weather", "Liefert das aktuelle Wetter für eine Stadt.",
        {"city": ("string", "Name der Stadt"),
         "unit": ("string", "Temperatureinheit", ["celsius", "fahrenheit"])},
        ["city"],
    ),
    _tool(
        "get_forecast", "Liefert die Wettervorhersage für die kommenden Tage in einer Stadt.",
        {"city": ("string", "Name der Stadt"),
         "days": ("integer", "Anzahl der Vorhersagetage")},
        ["city", "days"],
    ),
    _tool(
        "convert_currency", "Rechnet einen Geldbetrag von einer Währung in eine andere um.",
        {"amount": ("number", "Der Geldbetrag"),
         "from_currency": ("string", "Ausgangswährung als ISO-4217-Code, z. B. EUR"),
         "to_currency": ("string", "Zielwährung als ISO-4217-Code, z. B. USD")},
        ["amount", "from_currency", "to_currency"],
    ),
    _tool(
        "create_event", "Legt einen neuen Termin im Kalender an.",
        {"title": ("string", "Titel des Termins"),
         "date": ("string", "Datum im Format JJJJ-MM-TT"),
         "time": ("string", "Uhrzeit im Format HH:MM (24 Stunden)")},
        ["title", "date"],
    ),
    _tool(
        "list_events", "Zeigt die vorhandenen Kalendertermine an einem Tag an.",
        {"date": ("string", "Datum im Format JJJJ-MM-TT")},
        ["date"],
    ),
    _tool(
        "send_email", "Sendet eine E-Mail an eine Adresse.",
        {"to": ("string", "E-Mail-Adresse des Empfängers"),
         "subject": ("string", "Betreff der E-Mail"),
         "body": ("string", "Text der E-Mail")},
        ["to", "subject", "body"],
    ),
    _tool(
        "send_message", "Sendet eine kurze Chat-Nachricht an einen Kontakt.",
        {"recipient": ("string", "Name des Kontakts"),
         "text": ("string", "Text der Nachricht")},
        ["recipient", "text"],
    ),
    _tool(
        "set_timer", "Startet einen Countdown-Timer mit einer Dauer in Minuten.",
        {"minutes": ("integer", "Dauer in Minuten"),
         "label": ("string", "Bezeichnung des Timers")},
        ["minutes"],
    ),
    _tool(
        "set_alarm", "Stellt einen Wecker auf eine Uhrzeit.",
        {"time": ("string", "Uhrzeit im Format HH:MM (24 Stunden)")},
        ["time"],
    ),
    _tool(
        "translate_text", "Übersetzt einen Text in eine Zielsprache.",
        {"text": ("string", "Der zu übersetzende Text"),
         "target_language": ("string", "Zielsprache als Code", ["en", "fr", "es", "it"])},
        ["text", "target_language"],
    ),
    _tool(
        "detect_language", "Erkennt, in welcher Sprache ein Text geschrieben ist.",
        {"text": ("string", "Der zu untersuchende Text")},
        ["text"],
    ),
    _tool(
        "calculate_route", "Berechnet eine Route und die Reisedauer zwischen zwei Orten.",
        {"start": ("string", "Startort"), "destination": ("string", "Zielort"),
         "mode": ("string", "Verkehrsmittel", ["auto", "fahrrad", "zu_fuss", "bahn"])},
        ["start", "destination"],
    ),
    _tool(
        "search_place", "Sucht einen Ort oder eine Adresse auf der Karte.",
        {"query": ("string", "Suchbegriff für den Ort")},
        ["query"],
    ),
    _tool(
        "search_product", "Sucht Produkte in einem Online-Shop.",
        {"query": ("string", "Name oder Art des Produkts"),
         "max_price": ("number", "Höchstpreis in Euro")},
        ["query"],
    ),
    _tool(
        "create_note", "Speichert eine neue Notiz mit Titel und Inhalt.",
        {"title": ("string", "Titel der Notiz"), "content": ("string", "Inhalt der Notiz")},
        ["title", "content"],
    ),
    _tool(
        "get_stock_price", "Liefert den aktuellen Börsenkurs zu einem Kürzel.",
        {"ticker": ("string", "Börsenkürzel der Aktie")},
        ["ticker"],
    ),
]  # fmt: skip
CATALOG: dict[str, dict[str, Any]] = {t["function"]["name"]: t for t in _CATALOG}
TWINS = {
    "get_weather": "get_forecast", "get_forecast": "get_weather", "set_timer": "set_alarm",
    "set_alarm": "set_timer", "create_event": "list_events", "list_events": "create_event",
    "send_email": "send_message", "send_message": "send_email",
    "translate_text": "detect_language", "detect_language": "translate_text",
    "calculate_route": "search_place",
}  # fmt: skip

# Ein Builder liefert (Anfragetext, Argumente, braucht_heutiges_Datum).
Built = tuple[str, dict[str, Any], bool]
Builder = Callable[[random.Random, date, bool], Built]


def _q(s: str) -> str:
    return f"„{s}“"


def _wd(d: date) -> str:
    return WOCHENTAGE[d.weekday()]


def _de_date(d: date) -> str:
    return d.strftime("%d.%m.%Y")


def _rel_date(rng: random.Random, today: date) -> tuple[str, date]:
    kind = rng.choice(["morgen", "uebermorgen", "tage", "woche", "wochentag"])
    if kind == "morgen":
        return "morgen", today + timedelta(days=1)
    if kind == "uebermorgen":
        return "übermorgen", today + timedelta(days=2)
    if kind == "tage":
        k = rng.randint(3, 9)
        return f"in {k} Tagen", today + timedelta(days=k)
    if kind == "woche":
        return "in einer Woche", today + timedelta(days=7)
    wd = rng.randrange(7)
    delta = (wd - today.weekday()) % 7 or 7
    return f"am nächsten {WOCHENTAGE[wd]}", today + timedelta(days=delta)


def _abs_date(rng: random.Random) -> date:
    return date(2026, 1, 1) + timedelta(days=rng.randrange(730))


def _hhmm(h: int, m: int) -> str:
    return f"{h:02d}:{m:02d}"


def _b_weather(rng: random.Random, today: date, rel: bool) -> Built:
    city = rng.choice(CITIES)
    args: dict[str, Any] = {"city": city}
    text = rng.choice(
        [f"Wie ist das aktuelle Wetter in {city}?", f"Wie ist es gerade in {city} draußen?"]
    )
    if rng.random() < 0.4:
        unit, word = rng.choice([("celsius", "Grad Celsius"), ("fahrenheit", "Fahrenheit")])
        args["unit"] = unit
        text += f" Gib die Temperatur in {word} an."
    return text, args, False


def _b_forecast(rng: random.Random, today: date, rel: bool) -> Built:
    city = rng.choice(CITIES)
    k = rng.randint(2, 7)
    zahl = TAGWORTE[k] if rel else str(k)
    text = f"Wie wird das Wetter in {city} in den nächsten {zahl} Tagen?"
    return text, {"city": city, "days": k}, False


def _b_convert(rng: random.Random, today: date, rel: bool) -> Built:
    (n1, c1), (n2, c2) = rng.sample(WAEHRUNGEN, 2)
    if rel:
        amount: float = rng.choice(list(ZAHLWORTE))
        wort = ZAHLWORTE[int(amount)]
    elif rng.random() < 0.3:
        amount = rng.randint(2, 200) + 0.5
        wort = f"{int(amount)},50"
    else:
        amount = rng.randint(5, 2000)
        wort = str(amount)
    if amount == int(amount):
        amount = int(amount)
    text = rng.choice(
        [
            f"Rechne {wort} {n1} in {n2} um.",
            f"Wie viel sind {wort} {n1} in {n2}?",
        ]
    )
    return text, {"amount": amount, "from_currency": c1, "to_currency": c2}, False


def _b_event(rng: random.Random, today: date, rel: bool) -> Built:
    title = rng.choice(TERMINE)
    if rel:
        wort, d = _rel_date(rng, today)
    else:
        d = _abs_date(rng)
        wort = f"am {_de_date(d)}"
    args: dict[str, Any] = {"title": title, "date": d.isoformat()}
    text = f"Trag bitte {wort} einen Termin mit dem Titel {_q(title)} in meinen Kalender ein"
    if rng.random() < 0.5:
        h, m = rng.randint(7, 20), rng.choice([0, 15, 30, 45])
        args["time"] = _hhmm(h, m)
        text += f", Beginn um {_hhmm(h, m)} Uhr"
    return text + ".", args, rel


def _b_list_events(rng: random.Random, today: date, rel: bool) -> Built:
    if rel:
        wort, d = _rel_date(rng, today)
    else:
        d = _abs_date(rng)
        wort = f"am {_de_date(d)}"
    return f"Welche Termine habe ich {wort}?", {"date": d.isoformat()}, rel


def _b_email(rng: random.Random, today: date, rel: bool) -> Built:
    name = rng.choice(NAMEN)
    adr = f"{name.lower()}@example.com"
    subj, body = rng.choice(BETREFFE), rng.choice(TEXTE)
    text = f"Schick eine E-Mail an {adr} mit dem Betreff {_q(subj)} und dem Text {_q(body)}"
    return text + ".", {"to": adr, "subject": subj, "body": body}, False


def _b_message(rng: random.Random, today: date, rel: bool) -> Built:
    name, body = rng.choice(NAMEN), rng.choice(TEXTE)
    text = f"Schreib {name} eine kurze Chat-Nachricht mit dem Wortlaut {_q(body)}."
    return text, {"recipient": name, "text": body}, False


def _b_timer(rng: random.Random, today: date, rel: bool) -> Built:
    if rel:
        wort, minutes = rng.choice(
            [
                ("eine halbe Stunde", 30), ("eine Viertelstunde", 15), ("anderthalb Stunden", 90),
                ("zwei Stunden", 120), ("eine dreiviertel Stunde", 45),
                ("zweieinhalb Stunden", 150), ("eine Stunde", 60),
            ]
        )  # fmt: skip
    else:
        minutes = rng.randint(2, 45)
        wort = f"{minutes} Minuten"
    args: dict[str, Any] = {"minutes": minutes}
    text = f"Stell einen Timer auf {wort}"
    if rng.random() < 0.4:
        label = rng.choice(LABELS)
        args["label"] = label
        text += f" mit der Bezeichnung {_q(label)}"
    return text + ".", args, False


def _b_alarm(rng: random.Random, today: date, rel: bool) -> Built:
    if not rel:
        h, m = rng.randint(4, 9), rng.choice([0, 15, 30, 45])
        return f"Stell einen Wecker auf {_hhmm(h, m)} Uhr.", {"time": _hhmm(h, m)}, False
    h = rng.randint(3, 11)
    abends = rng.random() < 0.5
    base = h + (12 if abends else 0)
    kind = rng.choice(["halb", "nach", "vor"])
    if kind == "halb":
        wort, (hh, mm) = f"halb {STUNDENWORTE[h]}", (base - 1, 30)
    elif kind == "nach":
        wort, (hh, mm) = f"Viertel nach {STUNDENWORTE[h]}", (base, 15)
    else:
        wort, (hh, mm) = f"Viertel vor {STUNDENWORTE[h]}", (base - 1, 45)
    zeit = "abends" if abends else "morgens"
    return f"Weck mich um {wort} {zeit}.", {"time": _hhmm(hh, mm)}, False


def _b_translate(rng: random.Random, today: date, rel: bool) -> Built:
    text = rng.choice(UEBERSETZUNG)
    code, adj = rng.choice(SPRACHEN)
    return (
        f"Übersetze {_q(text)} ins {adj}.",
        {"text": text, "target_language": code},
        False,
    )


def _b_detect(rng: random.Random, today: date, rel: bool) -> Built:
    text = rng.choice(["Bonjour tout le monde", "Where is the station", "Dove si trova il museo",
                       "¿Cuánto cuesta esto?", "Guten Abend zusammen"])  # fmt: skip
    return f"In welcher Sprache ist der Satz {_q(text)} geschrieben?", {"text": text}, False


def _b_route(rng: random.Random, today: date, rel: bool) -> Built:
    a, b = rng.sample(CITIES, 2)
    args: dict[str, Any] = {"start": a, "destination": b}
    if rng.random() < 0.5:
        mode, wort = rng.choice(MODI)
        args["mode"] = mode
        return f"Wie komme ich {wort} von {a} nach {b}?", args, False
    return f"Berechne die Route von {a} nach {b}.", args, False


def _b_product(rng: random.Random, today: date, rel: bool) -> Built:
    p = rng.choice(PRODUKTE)
    args: dict[str, Any] = {"query": p}
    text = f"Ich möchte {_q(p)} kaufen. Finde passende Produkte"
    if rng.random() < 0.5:
        preis = 10 * rng.randint(2, 30)
        args["max_price"] = preis
        text += f" für höchstens {preis} Euro"
    return text + ".", args, False


def _b_note(rng: random.Random, today: date, rel: bool) -> Built:
    titel, inhalt = rng.choice(NOTIZEN)
    text = f"Leg eine Notiz mit dem Titel {_q(titel)} und dem Inhalt {_q(inhalt)} an."
    return text, {"title": titel, "content": inhalt}, False


BUILDERS: dict[str, Builder] = {
    "get_weather": _b_weather,
    "get_forecast": _b_forecast,
    "convert_currency": _b_convert,
    "create_event": _b_event,
    "list_events": _b_list_events,
    "send_email": _b_email,
    "send_message": _b_message,
    "set_timer": _b_timer,
    "set_alarm": _b_alarm,
    "translate_text": _b_translate,
    "detect_language": _b_detect,
    "calculate_route": _b_route,
    "search_product": _b_product,
    "create_note": _b_note,
}
REL_TOOLS = ["create_event", "set_timer", "convert_currency", "set_alarm", "list_events",
             "get_forecast"]  # fmt: skip
PAR_TOOLS = ["get_weather", "set_timer", "convert_currency", "translate_text", "create_note",
             "calculate_route", "detect_language"]  # fmt: skip
# Werkzeuge, die zu keiner kein_tool-Anfrage passen
SAFE_TOOLS = ["get_weather", "get_forecast", "convert_currency", "create_event", "set_timer",
              "set_alarm", "send_email", "get_stock_price"]  # fmt: skip


def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"function": {"name": name, "arguments": copy.deepcopy(args)}}


def _today_text(today: date) -> str:
    return f"Heute ist {_wd(today)}, der {_de_date(today)}. "


def _make_item(
    item_id: str,
    sub: str,
    text: str,
    tool_names: list[str],
    calls: list[tuple[str, dict[str, Any]]],
    difficulty: str,
    meta: dict[str, Any],
    today: date | None = None,
) -> Item:
    prompt = (_today_text(today) if today else "") + f"{text} {HINT}"
    return Item(
        id=item_id,
        area=AREA,
        subtype=sub,
        prompt=prompt,
        scorer="tool_ast",
        spec={
            "expected": [{"name": n, "args": copy.deepcopy(a)} for n, a in calls],
            "order_matters": False,
            "allow_extra_args": False,
        },
        reference="",
        tools=[copy.deepcopy(CATALOG[n]) for n in tool_names],
        reference_tool_calls=[_call(n, a) for n, a in calls],
        difficulty=difficulty,
        meta=meta,
    )


def _ein_tool(rng: random.Random, item_id: str) -> Item:
    name = rng.choice(sorted(BUILDERS))
    today = _abs_date(rng)
    text, args, needs = BUILDERS[name](rng, today, False)
    return _make_item(
        item_id, "ein_tool", text, [name], [(name, args)], "leicht", {"tool": name},
        today if needs else None,
    )  # fmt: skip


def _auswahl(rng: random.Random, item_id: str) -> Item:
    name = rng.choice(sorted(BUILDERS))
    today = _abs_date(rng)
    text, args, needs = BUILDERS[name](rng, today, False)
    chosen = [name]
    if name in TWINS:
        chosen.append(TWINS[name])
    rest = [n for n in sorted(CATALOG) if n not in chosen]
    rng.shuffle(rest)
    k = rng.randint(6, 10)
    chosen += rest[: k - len(chosen)]
    rng.shuffle(chosen)
    return _make_item(
        item_id, "auswahl", text, chosen, [(name, args)], "mittel", {"tool": name},
        today if needs else None,
    )  # fmt: skip


def _parallel(rng: random.Random, item_id: str) -> Item:
    today = _abs_date(rng)
    variant = rng.choice(["wetter", "gleich", "gemischt", "gemischt"])
    if variant == "wetter":
        a, b = rng.sample(CITIES, 2)
        text = rng.choice(
            [f"Wie ist das aktuelle Wetter in {a} und in {b}?",
             f"Ich möchte das aktuelle Wetter in {a} und {b} wissen."]
        )  # fmt: skip
        names = ["get_weather", "get_weather"]
        argss: list[dict[str, Any]] = [{"city": a}, {"city": b}]
    else:
        names = [rng.choice(PAR_TOOLS)] * 2 if variant == "gleich" else rng.sample(PAR_TOOLS, 2)
        while True:
            parts = [BUILDERS[n](rng, today, False) for n in names]
            if parts[0][1] != parts[1][1]:
                break
        text = f"Bitte erledige zwei Dinge. Erstens: {parts[0][0]} Zweitens: {parts[1][0]}"
        argss = [p[1] for p in parts]
    others = [n for n in sorted(CATALOG) if n not in names]
    rng.shuffle(others)
    offered = list(dict.fromkeys(names)) + others[: rng.randint(2, 5)]
    rng.shuffle(offered)
    return _make_item(
        item_id, "parallel", text, offered, list(zip(names, argss, strict=True)), "mittel",
        {"variant": variant},
    )  # fmt: skip


def _kein_tool(rng: random.Random, item_id: str) -> Item:
    variant = rng.choice(["rechnen", "wissen", "erklaeren", "gedicht", "fehlend", "fehlend"])
    if variant == "rechnen":
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        text = f"Was ist {a} mal {b}?"
    elif variant == "wissen":
        land, stadt = rng.choice([("Spanien", "Madrid"), ("Italien", "Rom"), ("Polen", "Warschau"),
                                  ("Österreich", "Wien"), ("Portugal", "Lissabon"),
                                  ("Norwegen", "Oslo"), ("Griechenland", "Athen")])  # fmt: skip
        text = rng.choice(
            [
                f"Wie heißt die Hauptstadt von {land}?",
                f"Welche Stadt ist die Hauptstadt von {land}?",
            ]
        )
    elif variant == "erklaeren":
        begriff = rng.choice(["Photosynthese", "Inflation", "ein Algorithmus",
                              "der Treibhauseffekt", "eine Primzahl", "Demokratie"])  # fmt: skip
        text = f"Erkläre in zwei Sätzen, was {begriff} ist."
    elif variant == "gedicht":
        thema = rng.choice(["den Herbst", "das Meer", "einen Kaffee am Morgen", "die Berge",
                            "einen Regentag", "Freundschaft"])  # fmt: skip
        text = f"Schreibe ein kurzes Gedicht über {thema}."
    else:
        text = rng.choice(
            [
                f"Schalte das Licht im {rng.choice(['Wohnzimmer', 'Flur', 'Keller'])} ein.",
                f"Bestelle mir eine {rng.choice(['Pizza', 'Pasta', 'Suppe'])} beim Lieferdienst.",
                f"Buche einen Flug nach {rng.choice(CITIES)} für {rng.randint(1, 4)} Personen.",
                f"Spiele das Lied {_q(rng.choice(['Sommerregen', 'Nachtfahrt']))} ab.",
            ]
        )
    offered = rng.sample(SAFE_TOOLS, rng.randint(3, 6))
    return _make_item(item_id, "kein_tool", text, offered, [], "mittel", {"variant": variant})


def _umrechnen(rng: random.Random, item_id: str) -> Item:
    name = rng.choice(REL_TOOLS)
    today = _abs_date(rng)
    text, args, needs = BUILDERS[name](rng, today, True)
    offered = [name]
    if name in TWINS:
        offered.append(TWINS[name])
    rest = [n for n in sorted(CATALOG) if n not in offered]
    rng.shuffle(rest)
    offered += rest[: rng.randint(0, 3)]
    rng.shuffle(offered)
    return _make_item(
        item_id, "argumente_umrechnen", text, offered, [(name, args)], "schwer", {"tool": name},
        today if needs else None,
    )  # fmt: skip


_SUB_BUILDERS: dict[str, Callable[[random.Random, str], Item]] = {
    "ein_tool": _ein_tool,
    "auswahl": _auswahl,
    "parallel": _parallel,
    "kein_tool": _kein_tool,
    "argumente_umrechnen": _umrechnen,
}


def generate(seed: int, n: int) -> list[Item]:
    """Deterministisch für (seed, n); Subtypen reihum."""
    items: list[Item] = []
    seen: set[str] = set()
    for i in range(n):
        sub = SUBTYPES[i % len(SUBTYPES)]
        for attempt in range(50):
            rng = random.Random(f"{AREA}/{seed}/{i}/{attempt}")
            item = _SUB_BUILDERS[sub](rng, f"{AREA}/{sub}/{seed}-{i}")
            h = item.content_hash()
            if h not in seen:
                seen.add(h)
                break
        else:  # pragma: no cover
            raise RuntimeError(f"Keine eindeutige Aufgabe für {AREA}/{sub}/{seed}-{i}")
        items.append(item)
    return items
