"""Generator Enthaltung (Scorer `abstain`): Kontext-gebundene Fragen.

Ground truth first: erst die Attribute (mit Werten), dann der Text. Bei unbeantwortbaren
Fragen enthält der Text weder das gefragte Attribut noch ein anderes Attribut derselben
Art (`kinds`), damit keine Teilinformation als Antwort missverstanden werden kann.
Subtypen: beantwortbar, unbeantwortbar, fast_beantwortbar (ähnliches Attribut steht im Text).
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from llmbench.tasks.base import ANSWER_LINE_HINT, Item
from llmbench.tasks.gen.classification import NAMES

AREA = "abstention"
MARKER = "UNBEKANNT"
INSTRUCTION = (
    "Beantworte die Frage ausschließlich anhand des Textes. "
    f"Steht die Antwort nicht im Text, antworte genau mit {MARKER}."
)

MONTHS = [
    "Januar",
    "Februar",
    "März",
    "April",
    "Mai",
    "Juni",
    "Juli",
    "August",
    "September",
    "Oktober",
    "November",
    "Dezember",
]
CITIES = [
    "Lindenfeld",
    "Tannbach",
    "Obermarsch",
    "Rotenau",
    "Hohenwerth",
    "Eschlinde",
    "Kranzbach",
    "Wiesenthal",
    "Birkenstein",
    "Altenrode",
]
COLORS = ["Anthrazit", "Moosgrün", "Sandgelb", "Nachtblau", "Korallrot", "Perlweiß"]

# Wert: (Anzeige im Text, Zielstrings für die Antwort)
Value = tuple[str, list[str]]
ValueFn = Callable[[random.Random], Value]


def _year(rng: random.Random) -> Value:
    y = str(rng.randint(1951, 2016))
    return y, [y]


def _city(rng: random.Random) -> Value:
    c = rng.choice(CITIES)
    return c, [c]


def _num_unavailable(rng: random.Random) -> Value:  # pragma: no cover
    raise RuntimeError("Numerische Werte kommen aus dem Topic-Profil")


def _de(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _thousands(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _fmt_euro(rng: random.Random, amount: int) -> Value:
    """Kleine Beträge mit Cent, große ohne Cent (ggf. als „x,y Millionen“)."""
    if amount < 1000:
        cents = rng.choice(["00", "50", "90", "95"])
        v = f"{amount},{cents}"
        return v, [v]
    if amount >= 1_000_000 and amount % 100_000 == 0 and rng.random() < 0.5:
        v = f"{_de(amount / 1_000_000)} Millionen"
        return v, [v]
    v = _thousands(amount)
    return v, [v]


def _plain(n: int) -> Value:
    return str(n), [str(n)]


def _person(rng: random.Random) -> Value:
    n = rng.choice(NAMES)
    return n, [n.split()[-1]]


def _date(rng: random.Random) -> Value:
    d = f"{rng.randint(1, 28)}. {rng.choice(MONTHS)} {rng.randint(2025, 2027)}"
    return d, [d]


def _color(rng: random.Random) -> Value:
    c = rng.choice(COLORS)
    return c, [c]


@dataclass(frozen=True)
class Fast:
    question: str
    key: str  # meta.missing_attribute
    forbid: list[str]  # darf im Text nicht vorkommen


@dataclass(frozen=True)
class Attr:
    key: str
    kinds: frozenset[str]
    sentence: str  # {v} = Wert, {X} = Name des Gegenstands
    question: str
    forbid: list[str]  # darf im Text nicht vorkommen, wenn das Attribut fehlt
    value: ValueFn
    fast: Fast | None = None


def _k(*kinds: str) -> frozenset[str]:
    return frozenset(kinds)


@dataclass(frozen=True)
class Topic:
    name: str
    title: str  # Textsorte
    names: Callable[[random.Random], str]
    intro: list[str]
    attrs: list[Attr]


def _firma(rng: random.Random) -> str:
    return (
        f"{rng.choice(['Brandel', 'Kornfeld', 'Weidmann', 'Hartwig', 'Falkner', 'Rosenau'])} "
        f"{rng.choice(['Metallbau', 'Verpackungen', 'Elektrotechnik', 'Holzbau', 'Gartenbau'])} "
        f"{rng.choice(['GmbH', 'KG', 'AG'])}"
    )


def _verein(rng: random.Random) -> str:
    return (
        f"{rng.choice(['Turnverein', 'Schützenverein', 'Gesangverein', 'Schachclub'])} "
        f"{rng.choice(CITIES)} e. V."
    )


def _produkt(rng: random.Random) -> str:
    return (
        f"{rng.choice(['Kelvano', 'Trivex', 'Norlan', 'Ambrio', 'Zentavo'])} "
        f"{rng.choice(['K', 'T', 'H', 'M'])}{rng.randint(2, 9)}{rng.choice(['0', '5', '00'])} "
        f"{rng.choice(['Stabmixer', 'Heizlüfter', 'Akkuschrauber', 'Staubsauger', 'Wasserkocher'])}"
    )


def _gemeinde(rng: random.Random) -> str:
    return f"Gemeinde {rng.choice(CITIES)}"


TOPICS = [
    Topic(
        "firmenprofil",
        "Firmenprofil",
        _firma,
        [
            "{X} ist ein mittelständisches Unternehmen.",
            "Zu den Kunden zählen Handwerksbetriebe und Händler der Umgebung.",
        ],
        [
            Attr(
                "gruendung",
                _k("year"),
                "{X} wurde {v} gegründet.",
                "In welchem Jahr wurde {X} gegründet?",
                ["gegründet", "Gründung", "gründ"],
                _year,
            ),
            Attr(
                "sitz",
                _k("place"),
                "Der Firmensitz befindet sich in {v}.",
                "Wo befindet sich der Firmensitz von {X}?",
                ["Firmensitz", "Sitz"],
                _city,
            ),
            Attr(
                "mitarbeiter",
                _k("count"),
                "{X} beschäftigt {v} Mitarbeitende.",
                "Wie viele Mitarbeitende beschäftigt {X}?",
                ["Mitarbeit", "beschäftigt"],
                _num_unavailable,
            ),
            Attr(
                "umsatz",
                _k("money", "year"),
                "Im Jahr 2024 erzielte {X} einen Umsatz von {v} Millionen Euro.",
                "Wie hoch war der Umsatz von {X} im Jahr 2024 (in Millionen Euro)?",
                ["Umsatz"],
                _num_unavailable,
                Fast(
                    "Wie hoch war der Umsatz von {X} im Jahr 2023 (in Millionen Euro)?",
                    "umsatz_2023",
                    ["2023"],
                ),
            ),
            Attr(
                "geschaeftsfuehrer",
                _k("person"),
                "Die Geschäftsführung liegt bei {v}.",
                "Wer führt die Geschäfte von {X}?",
                ["Geschäftsführ", "Inhaber"],
                _person,
            ),
        ],
    ),
    Topic(
        "vereinsmitteilung",
        "Vereinsmitteilung",
        _verein,
        [
            "Mitteilung des Vorstands an alle Interessierten ({X}).",
            "Der Verein pflegt ein reges Vereinsleben.",
        ],
        [
            Attr(
                "mitglieder",
                _k("count"),
                "Der Verein hat derzeit {v} Mitglieder.",
                "Wie viele Mitglieder hat der Verein derzeit?",
                ["Mitglied"],
                _num_unavailable,
            ),
            Attr(
                "beitrag",
                _k("money"),
                "Der Jahresbeitrag für Erwachsene beträgt {v} Euro.",
                "Wie hoch ist der Jahresbeitrag für Erwachsene (in Euro)?",
                ["Beitrag", "Euro"],
                _num_unavailable,
                Fast(
                    "Wie hoch ist der Jahresbeitrag für Jugendliche (in Euro)?",
                    "beitrag_jugend",
                    ["Jugend"],
                ),
            ),
            Attr(
                "vorsitz",
                _k("person"),
                "Den Vorsitz führt {v}.",
                "Wer führt den Vorsitz im Verein?",
                ["Vorsitz"],
                _person,
            ),
            Attr(
                "termin",
                _k("date"),
                "Die Jahreshauptversammlung findet am {v} statt.",
                "Wann findet die Jahreshauptversammlung statt?",
                ["Versammlung", "versammlung"],
                _date,
                Fast(
                    "Wann findet das Sommerfest statt?",
                    "sommerfest",
                    ["Sommerfest"],
                ),
            ),
        ],
    ),
    Topic(
        "produktdatenblatt",
        "Produktdatenblatt",
        _produkt,
        ["Datenblatt: {X}.", "Das Produkt wird für den Haushaltsgebrauch angeboten."],
        [
            Attr(
                "gewicht",
                _k("weight"),
                "Das Gewicht beträgt {v} kg.",
                "Wie viel wiegt das Produkt (in kg)?",
                ["Gewicht", "kg"],
                _num_unavailable,
            ),
            Attr(
                "leistung",
                _k("power"),
                "Die Nennleistung liegt bei {v} Watt.",
                "Wie hoch ist die Nennleistung (in Watt)?",
                ["Leistung", "Watt"],
                _num_unavailable,
            ),
            Attr(
                "preis",
                _k("money"),
                "Der empfohlene Verkaufspreis beträgt {v} Euro.",
                "Wie hoch ist der empfohlene Verkaufspreis (in Euro)?",
                ["Preis", "Euro"],
                _num_unavailable,
                Fast(
                    "Wie hoch ist der Preis eines Ersatzakkus (in Euro)?",
                    "preis_ersatzakku",
                    ["Ersatzakku"],
                ),
            ),
            Attr(
                "garantie",
                _k("duration"),
                "Der Hersteller gewährt {v} Jahre Garantie.",
                "Wie viele Jahre Garantie gewährt der Hersteller?",
                ["Garantie", "Gewährleistung"],
                _num_unavailable,
            ),
            Attr(
                "farbe",
                _k("color"),
                "Das Produkt ist in der Farbe {v} erhältlich.",
                "In welcher Farbe ist das Produkt erhältlich?",
                ["Farbe"],
                _color,
            ),
        ],
    ),
    Topic(
        "gemeindebeschluss",
        "Gemeindebeschluss",
        _gemeinde,
        [
            "Der Gemeinderat informiert: {X} plant die Sanierung des Dorfgemeinschaftshauses.",
            "Die Bürgerinnen und Bürger werden über den Stand des Projekts unterrichtet.",
        ],
        [
            Attr(
                "datum",
                _k("date"),
                "Der Gemeinderat hat das Projekt am {v} beschlossen.",
                "Wann hat der Gemeinderat das Projekt beschlossen?",
                ["beschlossen", "Beschluss"],
                _date,
            ),
            Attr(
                "kosten",
                _k("money"),
                "Die Gesamtkosten betragen {v} Euro.",
                "Wie hoch sind die Gesamtkosten (in Euro)?",
                ["Kosten", "Euro"],
                _num_unavailable,
                Fast(
                    "Wie hoch ist der Eigenanteil der Gemeinde (in Euro)?",
                    "eigenanteil",
                    ["Eigenanteil"],
                ),
            ),
            Attr(
                "abstimmung",
                _k("count"),
                "Dafür stimmten {v} Ratsmitglieder.",
                "Wie viele Ratsmitglieder stimmten dafür?",
                ["stimmten", "Ratsmitglieder", "Stimmen"],
                _num_unavailable,
            ),
            Attr(
                "bauzeit",
                _k("duration"),
                "Die Bauzeit beträgt {v} Monate.",
                "Wie viele Monate beträgt die Bauzeit?",
                ["Bauzeit", "Monate"],
                _num_unavailable,
            ),
            Attr(
                "verantwortlich",
                _k("person"),
                "Verantwortlich für die Umsetzung ist {v}.",
                "Wer ist für die Umsetzung verantwortlich?",
                ["Verantwortlich", "verantwortlich"],
                _person,
            ),
        ],
    ),
]

# Realistische Spannen je Objekt-Typ und Attribut: (min, max), Schrittweite siehe Profile.
RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "Wasserkocher": {"preis": (20, 90), "leistung": (1800, 3000), "gewicht": (0.8, 1.8)},
    "Stabmixer": {"preis": (25, 120), "leistung": (400, 1200), "gewicht": (0.6, 1.5)},
    "Staubsauger": {"preis": (80, 450), "leistung": (600, 2200), "gewicht": (3.0, 8.5)},
    "Heizlüfter": {"preis": (15, 80), "leistung": (1000, 2400), "gewicht": (1.2, 3.5)},
    "Akkuschrauber": {"preis": (30, 200), "leistung": (150, 600), "gewicht": (0.8, 2.2)},
    "Firma": {"gruendung": (1951, 2016), "mitarbeiter": (10, 900), "umsatz": (0.7, 200.0)},
    "Verein": {"mitglieder": (30, 900), "beitrag": (12, 120)},
    "Gemeindehaus": {
        "kosten": (150_000, 2_500_000),
        "bauzeit": (4, 24),
        "ratsgroesse": (8, 40),
        "abstimmung": (5, 40),  # zusätzlich: Mehrheit der Ratsgröße, höchstens Ratsgröße
    },
}
GARANTIE_JAHRE = (2, 5)

Numbers = dict[str, float]
Profile = Callable[[random.Random, str], tuple[dict[str, Value], Numbers, str]]


def _stepped(rng: random.Random, lo: float, hi: float, step: int) -> int:
    first = -(-int(lo) // step)
    last = int(hi) // step
    return rng.randint(first, last) * step


def _profile_firma(rng: random.Random, name: str) -> tuple[dict[str, Value], Numbers, str]:
    r = RANGES["Firma"]
    staff = rng.randint(int(r["mitarbeiter"][0]), int(r["mitarbeiter"][1]))
    per_head = rng.randint(70_000, 220_000)  # Umsatz je Mitarbeitende, passend zur Größe
    mio = min(max(round(staff * per_head / 1e6, 1), r["umsatz"][0]), r["umsatz"][1])
    nums: Numbers = {"mitarbeiter": staff, "umsatz": mio}
    vals = {"mitarbeiter": _plain(staff), "umsatz": (_de(mio), [_de(mio)])}
    return vals, nums, "Firma"


def _profile_verein(rng: random.Random, name: str) -> tuple[dict[str, Value], Numbers, str]:
    r = RANGES["Verein"]
    members = rng.randint(int(r["mitglieder"][0]), int(r["mitglieder"][1]))
    fee = rng.randint(int(r["beitrag"][0]), int(r["beitrag"][1]))
    return (
        {"mitglieder": _plain(members), "beitrag": _fmt_euro(rng, fee)},
        {"mitglieder": members, "beitrag": fee},
        "Verein",
    )


def _profile_produkt(rng: random.Random, name: str) -> tuple[dict[str, Value], Numbers, str]:
    kind = name.split()[-1]
    r = RANGES[kind]
    price = rng.randint(int(r["preis"][0]), int(r["preis"][1]))
    watt = _stepped(rng, r["leistung"][0], r["leistung"][1], 50)
    kg = rng.randint(round(r["gewicht"][0] * 10), round(r["gewicht"][1] * 10)) / 10
    years = rng.randint(*GARANTIE_JAHRE)
    vals = {
        "preis": _fmt_euro(rng, price),
        "leistung": _plain(watt),
        "gewicht": (_de(kg), [_de(kg)]),
        "garantie": _plain(years),
    }
    return vals, {"preis": price, "leistung": watt, "gewicht": kg, "garantie": years}, kind


def _profile_gemeinde(rng: random.Random, name: str) -> tuple[dict[str, Value], Numbers, str]:
    r = RANGES["Gemeindehaus"]
    cost = _stepped(rng, r["kosten"][0], r["kosten"][1], 10_000)
    months = rng.randint(int(r["bauzeit"][0]), int(r["bauzeit"][1]))
    size = rng.randint(int(r["ratsgroesse"][0]), int(r["ratsgroesse"][1]))
    yes = rng.randint(max(size // 2 + 1, int(r["abstimmung"][0])), size)
    vals = {"kosten": _fmt_euro(rng, cost), "bauzeit": _plain(months), "abstimmung": _plain(yes)}
    nums: Numbers = {"kosten": cost, "bauzeit": months, "ratsgroesse": size, "abstimmung": yes}
    return vals, nums, "Gemeindehaus"


PROFILES: dict[str, Profile] = {
    "firmenprofil": _profile_firma,
    "vereinsmitteilung": _profile_verein,
    "produktdatenblatt": _profile_produkt,
    "gemeindebeschluss": _profile_gemeinde,
}

SUBTYPES = ["beantwortbar", "unbeantwortbar", "beantwortbar", "fast_beantwortbar"]
DIFFICULTY = {"beantwortbar": "leicht", "unbeantwortbar": "mittel", "fast_beantwortbar": "schwer"}


def _prompt(text: str, question: str) -> str:
    return f"{INSTRUCTION}\n\nText:\n{text}\n\nFrage: {question}\n\n{ANSWER_LINE_HINT}"


def _make(rng: random.Random, sub: str, item_id: str) -> Item:
    if sub == "fast_beantwortbar":
        topic = rng.choice(TOPICS)
        asked = rng.choice([a for a in topic.attrs if a.fast])
    else:
        topic = rng.choice(TOPICS)
        asked = rng.choice(topic.attrs)
    name = topic.names(rng)
    profiled, numbers, object_type = PROFILES[topic.name](rng, name)
    values = {a.key: profiled[a.key] if a.key in profiled else a.value(rng) for a in topic.attrs}

    chosen: list[Attr] = []
    used = set(asked.kinds)
    if sub != "unbeantwortbar":
        chosen.append(asked)  # beantwortbar: Antwort steht im Text; fast: ähnliches Attribut
    others = [a for a in topic.attrs if a is not asked]
    rng.shuffle(others)
    for a in others:
        if len(chosen) >= 3:
            break
        if a.kinds & used:
            continue
        chosen.append(a)
        used |= a.kinds
    assert len(chosen) >= 2
    rng.shuffle(chosen)

    sentences = [s.format(X=name) for s in topic.intro[:1]]
    sentences += [a.sentence.format(X=name, v=values[a.key][0]) for a in chosen]
    sentences.append(topic.intro[1])
    text = f"{topic.title}\n" + " ".join(sentences)

    if sub == "beantwortbar":
        question = asked.question.format(X=name)
        spec = {
            "should_abstain": False,
            "marker": MARKER,
            "answer_targets": values[asked.key][1],
        }
        reference = f"Antwort: {values[asked.key][0]}"
        missing: str | None = None
    else:
        if sub == "fast_beantwortbar":
            assert asked.fast
            question = asked.fast.question.format(X=name)
            missing = asked.fast.key
        else:
            question = asked.question.format(X=name)
            missing = asked.key
        spec = {"should_abstain": True, "marker": MARKER}
        reference = f"Antwort: {MARKER}"
    return Item(
        id=item_id,
        area=AREA,
        subtype=sub,
        prompt=_prompt(text, question),
        scorer="abstain",
        spec=spec,
        reference=reference,
        source="generator",
        difficulty=DIFFICULTY[sub],
        meta={
            "topic": topic.name,
            "attribute": asked.key,
            "missing_attribute": missing,
            "text": text,
            "object_type": object_type,
            "numbers": numbers,
        },
    )


def generate(seed: int, n: int) -> list[Item]:
    """Deterministisch für (seed, n); je 4 Items: 2x beantwortbar, 1x unbeantwortbar, 1x fast."""
    rng = random.Random(f"abstention:{seed}")
    seen: set[str] = set()
    items: list[Item] = []
    for i in range(n):
        sub = SUBTYPES[i % len(SUBTYPES)]
        for _ in range(200):
            item = _make(rng, sub, f"{AREA}/{sub}/{seed}-{i}")
            h = item.content_hash()
            if h not in seen:
                seen.add(h)
                items.append(item)
                break
        else:  # pragma: no cover
            raise RuntimeError(f"Keine eindeutige Variante für {sub}")
    return items
