"""Generator Rechnen & Logik (ground truth first, exakte Ergebnisse mit `Fraction`).

Scorer: `number` (Geld: abs_tol 0.01, sonst abs_tol 0 bei exakt darstellbaren Werten) bzw.
`date` (Subtyp datum_frist). Subtypen: prozent, dreisatz, einheiten, zinsen, datum_frist,
tabelle, logik. Die Referenz enthält einen kurzen Rechenweg und die Zeile „Antwort: …“
im deutschen Zahlformat.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable
from datetime import date, timedelta
from fractions import Fraction
from typing import Any

from llmbench.tasks.base import ANSWER_LINE_HINT, Item

AREA = "math_logic"
SUBTYPES = ["prozent", "dreisatz", "einheiten", "zinsen", "datum_frist", "tabelle", "logik"]

NAMEN = [
    "Anna", "Ben", "Clara", "David", "Elif", "Felix", "Greta", "Hannes", "Ida", "Jonas",
    "Katja", "Lukas", "Mira", "Niklas", "Olga", "Paul",
]  # fmt: skip
# (Nominalphrase mit Artikel, Preisspanne in Euro) - Nomen immer großgeschrieben
PRODUKTE: list[tuple[str, int, int]] = [
    ("Ein Fahrrad", 300, 2500),
    ("Eine Jacke", 40, 300),
    ("Ein Fernseher", 250, 1800),
    ("Ein Sofa", 300, 2000),
    ("Ein Rucksack", 20, 150),
    ("Eine Kaffeemaschine", 30, 800),
    ("Ein Staubsauger", 80, 700),
    ("Ein Paar Wanderschuhe", 60, 250),
]
MONATE = [
    "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
    "Oktober", "November", "Dezember",
]  # fmt: skip
DATUM_DINGE = [
    ("Eine Rechnung vom {d}", "hat ein Zahlungsziel von {n} {u}. Bis wann muss bezahlt werden?"),
    ("Ein Paket wurde am {d} verschickt", "und kommt nach {n} {u} an. Wann kommt es an?"),
    ("Ein Vertrag beginnt am {d}", "und hat eine Laufzeit von {n} {u}. Wann endet er?"),
]  # fmt: skip


def _int_de(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _de(f: Fraction) -> str:
    """Exakten Bruch mit höchstens 3 Nachkommastellen deutsch formatieren."""
    neg = f < 0
    f = abs(f)
    for dec in range(4):
        if (f * 10**dec).denominator == 1:
            scaled = int(f * 10**dec)
            break
    else:  # pragma: no cover
        raise ValueError(f"nicht exakt darstellbar: {f}")
    whole, frac = divmod(scaled, 10**dec)
    out = _int_de(whole) + (f",{frac:0{dec}d}" if dec else "")
    return "-" + out if neg else out


def _eur(cents: int) -> str:
    return f"{_int_de(cents // 100)},{cents % 100:02d}"


def _date_de(d: date) -> str:
    return d.strftime("%d.%m.%Y")


def _date_long(d: date, rng: random.Random) -> str:
    if rng.random() < 0.5:
        return f"{d.day}. {MONATE[d.month - 1]} {d.year}"
    return _date_de(d)


def _number_item(
    item_id: str,
    sub: str,
    task: str,
    target: Fraction,
    ref_text: str,
    unit: str,
    money: bool,
    difficulty: str,
    meta: dict[str, Any],
) -> Item:
    prompt = f"Löse die folgende Aufgabe.\n\n{task}\n\n{ANSWER_LINE_HINT}"
    ans = f"Antwort: {_de(target)}" + (f" {unit}" if unit else "")
    return Item(
        id=item_id,
        area=AREA,
        subtype=sub,
        prompt=prompt,
        scorer="number",
        spec={"target": float(target), "abs_tol": 0.01 if money else 0.0},
        reference=f"{ref_text}\n{ans}",
        difficulty=difficulty,
        meta=meta,
    )


def _prozent(rng: random.Random, item_id: str) -> Item:
    variant = rng.choice(["rabatt", "steigerung_wert", "steigerung_prozent", "brutto", "netto"])
    if variant == "rabatt":
        produkt, lo, hi = rng.choice(PRODUKTE)
        p = 20 * rng.randint(lo * 5, hi * 5)  # Cent, Vielfaches von 0,20 €
        r = 5 * rng.randint(1, 8)
        nachlass = p * r // 100
        res = p - nachlass
        task = (
            f"{produkt} kostet {_eur(p)} €. Im Schlussverkauf werden "
            f"{r} % Rabatt gewährt. Wie viel Euro kostet der Artikel nach dem Rabatt?"
        )
        ref = (
            f"Rabatt: {_eur(p)} € · {r} % = {_eur(nachlass)} €; "
            f"Preis: {_eur(p)} − {_eur(nachlass)} = {_eur(res)} €."
        )
        return _number_item(
            item_id,
            "prozent",
            task,
            Fraction(res, 100),
            ref,
            "€",
            True,
            "leicht",
            {"variant": variant},
        )
    if variant == "steigerung_wert":
        a = 500 * rng.randint(80, 360)  # Cent: 400 bis 1.800 €
        p = 5 * rng.randint(1, 12)
        res = a * (100 + p) // 100
        task = (
            f"Die Monatsmiete von {_eur(a)} € steigt um {p} %. Wie hoch ist die neue Miete in Euro?"
        )
        ref = f"Erhöhung: {_eur(a)} € · {p} % = {_eur(a * p // 100)} €; neue Miete: {_eur(res)} €."
        return _number_item(
            item_id,
            "prozent",
            task,
            Fraction(res, 100),
            ref,
            "€",
            True,
            "leicht",
            {"variant": variant},
        )
    if variant == "steigerung_prozent":
        a = 20 * rng.randint(5, 500)
        p = 5 * rng.randint(1, 14)
        b = a * (100 + p) // 100
        task = (
            f"Der Preis eines Produkts ist von {_int_de(a)} € auf {_int_de(b)} € gestiegen. "
            "Um wie viel Prozent ist er gestiegen?"
        )
        diff = _int_de(b - a)
        ref = f"Differenz {_int_de(b)} − {_int_de(a)} = {diff}; {diff} / {_int_de(a)} = {p} %."
        return _number_item(
            item_id, "prozent", task, Fraction(p), ref, "%", False, "mittel", {"variant": variant}
        )
    rate = rng.choice([7, 19])
    netto = rng.randint(10, 5000)
    brutto = netto * (100 + rate)  # in Cent
    if variant == "brutto":
        task = (
            f"Ein Artikel kostet netto {_int_de(netto)},00 €. Die Mehrwertsteuer beträgt {rate} %. "
            "Wie hoch ist der Bruttopreis in Euro?"
        )
        ref = f"Brutto: {netto} € · {_de(Fraction(100 + rate, 100))} = {_eur(brutto)} €."
        return _number_item(
            item_id,
            "prozent",
            task,
            Fraction(brutto, 100),
            ref,
            "€",
            True,
            "mittel",
            {"variant": variant},
        )
    task = (
        f"Ein Artikel kostet inklusive {rate} % Mehrwertsteuer {_eur(brutto)} €. "
        "Wie hoch ist der Nettopreis in Euro?"
    )
    ref = f"Netto: {_eur(brutto)} € / {_de(Fraction(100 + rate, 100))} = {_eur(netto * 100)} €."
    return _number_item(
        item_id, "prozent", task, Fraction(netto), ref, "€", True, "mittel", {"variant": variant}
    )


def _dreisatz(rng: random.Random, item_id: str) -> Item:
    variant = rng.choice(["preis", "arbeiter", "verbrauch"])
    if variant == "preis":
        u = 5 * rng.randint(20, 2000)
        n, m = rng.sample(range(2, 31), 2)
        task = (
            f"{n} Stück einer Ware kosten zusammen {_eur(n * u)} €. Wie viel Euro kosten "
            f"{m} Stück der gleichen Ware?"
        )
        ref = (
            f"Preis pro Stück: {_eur(n * u)} € / {n} = {_eur(u)} €; "
            f"{m} · {_eur(u)} € = {_eur(m * u)} €."
        )
        return _number_item(
            item_id,
            "dreisatz",
            task,
            Fraction(m * u, 100),
            ref,
            "€",
            True,
            "leicht",
            {"variant": variant},
        )
    if variant == "arbeiter":
        while True:
            w, d = rng.randint(2, 12), rng.randint(2, 30)
            teiler = [m for m in range(1, 41) if (w * d) % m == 0 and m != w]
            if teiler:
                break
        m = rng.choice(teiler)
        task = (
            f"{w} Arbeiter brauchen für eine Aufgabe {d} Tage. Wie viele Tage brauchen {m} "
            "Arbeiter bei gleicher Arbeitsleistung?"
        )
        ref = f"Gesamtaufwand: {w} · {d} = {w * d} Arbeitertage; {w * d} / {m} = {w * d // m} Tage."
        return _number_item(
            item_id,
            "dreisatz",
            task,
            Fraction(w * d // m),
            ref,
            "Tage",
            False,
            "mittel",
            {"variant": variant},
        )
    a = rng.randint(4, 12)
    s = 50 * rng.randint(2, 40)
    res = Fraction(a * s, 100)
    task = (
        f"Ein Auto verbraucht {a} Liter Kraftstoff auf 100 km. Wie viele Liter benötigt es "
        f"für die Strecke von {_int_de(s)} km?"
    )
    faktor = _de(Fraction(s, 100))
    ref = (
        f"{a} Liter je 100 km; {_int_de(s)} km sind {faktor} · 100 km; "
        f"{faktor} · {a} = {_de(res)} Liter."
    )
    return _number_item(
        item_id, "dreisatz", task, res, ref, "Liter", False, "leicht", {"variant": variant}
    )


def _einheiten(rng: random.Random, item_id: str) -> Item:
    variant = rng.choice(["kmh_ms", "ms_kmh", "l_ml", "ml_l", "min_h", "h_min"])
    meta = {"variant": variant}
    if variant == "kmh_ms":
        v = 9 * rng.randint(2, 20)
        res = Fraction(v * 5, 18)
        task = f"Ein Zug fährt mit {v} km/h. Wie schnell ist er in Metern pro Sekunde (m/s)?"
        ref = f"{v} km/h = {_int_de(v * 1000)} m / 3.600 s = {_de(res)} m/s."
        return _number_item(item_id, "einheiten", task, res, ref, "m/s", False, "mittel", meta)
    if variant == "ms_kmh":
        u = Fraction(rng.randint(10, 400), 10)
        res = u * Fraction(18, 5)
        task = (
            f"Ein Radfahrer bewegt sich mit {_de(u)} m/s. Wie schnell ist das in Kilometern "
            "pro Stunde (km/h)?"
        )
        ref = f"{_de(u)} m/s · 3,6 = {_de(res)} km/h."
        return _number_item(item_id, "einheiten", task, res, ref, "km/h", False, "mittel", meta)
    if variant == "l_ml":
        liter = Fraction(rng.randint(1, 500), 100)
        res = liter * 1000
        task = f"Ein Behälter fasst {_de(liter)} Liter. Wie viele Milliliter sind das?"
        ref = f"{_de(liter)} · 1.000 = {_de(res)} ml."
        return _number_item(item_id, "einheiten", task, res, ref, "ml", False, "leicht", meta)
    if variant == "ml_l":
        ml = 10 * rng.randint(5, 999)
        res = Fraction(ml, 1000)
        task = f"Eine Flasche enthält {_int_de(ml)} Milliliter. Wie viele Liter sind das?"
        ref = f"{_int_de(ml)} / 1.000 = {_de(res)} l."
        return _number_item(item_id, "einheiten", task, res, ref, "Liter", False, "leicht", meta)
    if variant == "min_h":
        mi = 3 * rng.randint(10, 300)
        res = Fraction(mi, 60)
        task = (
            f"Ein Film dauert {_int_de(mi)} Minuten. Wie viele Stunden sind das (als Dezimalzahl)?"
        )
        ref = f"{_int_de(mi)} / 60 = {_de(res)} Stunden."
        return _number_item(item_id, "einheiten", task, res, ref, "Stunden", False, "leicht", meta)
    h = Fraction(rng.randint(2, 80), 4)
    res = h * 60
    task = f"Eine Reise dauert {_de(h)} Stunden. Wie viele Minuten sind das?"
    ref = f"{_de(h)} · 60 = {_de(res)} Minuten."
    return _number_item(item_id, "einheiten", task, res, ref, "Minuten", False, "leicht", meta)


def _zinsen(rng: random.Random, item_id: str) -> Item:
    while True:
        k = 100 * rng.randint(10, 500)
        p = Fraction(rng.choice([1, 2, 3, 4, 5, 6, 3, 4]) * 2 + rng.choice([0, 1]), 2)
        monate = rng.choice([3, 6, 9, 12, 18, 24, 36])
        z = Fraction(k) * p / 100 * Fraction(monate, 12)
        if (z * 100).denominator == 1:
            break
    laufzeit = (
        f"{monate // 12} Jahre"
        if monate % 12 == 0 and monate > 12
        else ("1 Jahr" if monate == 12 else f"{monate} Monate")
    )
    t = Fraction(monate, 12)
    t_text = _de(t) if monate % 12 == 0 else f"{monate}/12"
    weg = f"Z = K · p/100 · t = {_int_de(k)} · {_de(p)}/100 · {t_text}"
    if rng.random() < 0.5:
        task = (
            f"Ein Kapital von {_int_de(k)} € wird {laufzeit} lang mit einem einfachen "
            f"Zinssatz von {_de(p)} % pro Jahr angelegt (ohne Zinseszins). Wie hoch sind "
            "die Zinsen in Euro?"
        )
        ref = f"{weg} = {_de(z)} €."
        return _number_item(
            item_id, "zinsen", task, z, ref, "€", True, "mittel", {"variant": "zinsen"}
        )
    task = (
        f"Ein Kapital von {_int_de(k)} € wird {laufzeit} lang mit einem einfachen "
        f"Zinssatz von {_de(p)} % pro Jahr angelegt (ohne Zinseszins). Wie hoch ist das "
        "Guthaben in Euro am Ende der Laufzeit?"
    )
    ref = f"{weg} = {_de(z)} €; Guthaben: {_int_de(k)} + {_de(z)} = {_de(k + z)} €."
    return _number_item(
        item_id, "zinsen", task, k + z, ref, "€", True, "mittel", {"variant": "endkapital"}
    )


def _datum_frist(rng: random.Random, item_id: str) -> Item:
    start = date(2026, 1, 1) + timedelta(days=rng.randrange(730))
    wochen = rng.random() < 0.4
    n = rng.randint(1, 16) if wochen else rng.randint(10, 120)
    unit = ("Woche" if n == 1 else "Wochen") if wochen else "Tagen"
    ziel = start + timedelta(days=7 * n if wochen else n)
    kopf, rest = rng.choice(DATUM_DINGE)
    task = (
        f"{kopf.format(d=_date_long(start, rng))} {rest.format(n=n, u=unit)} "
        "Gib das Datum im Format TT.MM.JJJJ an."
    )
    tage = 7 * n if wochen else n
    ref = f"{_date_de(start)} + {tage} Tage = {_date_de(ziel)}.\nAntwort: {_date_de(ziel)}"
    return Item(
        id=item_id,
        area=AREA,
        subtype="datum_frist",
        prompt=f"Löse die folgende Aufgabe.\n\n{task}\n\n{ANSWER_LINE_HINT}",
        scorer="date",
        spec={"target": ziel.isoformat()},
        reference=ref,
        difficulty="mittel",
        meta={"einheit": unit},
    )


def _tabelle(rng: random.Random, item_id: str) -> Item:
    rows = rng.randint(4, 6)
    first = rng.randint(0, 12 - rows)
    monate = MONATE[first : first + rows]
    cols = [("Menge", "Stück", 10, 200), ("Umsatz (€)", "€", 100, 5000)]
    data: list[list[int]] = []
    for _, _, lo, hi in cols:
        vals = [rng.randint(lo, hi) for _ in range(rows)]
        vals[-1] += (-sum(vals)) % rows  # Summe durch Zeilenzahl teilbar
        data.append(vals)
    ci = rng.randrange(2)
    name, unit, _, _ = cols[ci]
    op = rng.choice(["Summe", "Durchschnitt"])
    lines = ["| Monat | Menge | Umsatz (€) |", "|---|---|---|"]
    for r in range(rows):
        lines.append(f"| {monate[r]} | {_int_de(data[0][r])} | {_int_de(data[1][r])} |")
    total = sum(data[ci])
    res = Fraction(total) if op == "Summe" else Fraction(total, rows)
    plus = " + ".join(_int_de(v) for v in data[ci])
    ref = f"{plus} = {_int_de(total)}" + (
        f"; {_int_de(total)} / {rows} = {_de(res)}" if op == "Durchschnitt" else ""
    )
    wort = "die Summe" if op == "Summe" else "den Durchschnitt (arithmetisches Mittel)"
    task = (
        "Gegeben ist die folgende Tabelle:\n\n"
        + "\n".join(lines)
        + f"\n\nBerechne {wort} der Spalte „{name}“."
    )
    return _number_item(item_id, "tabelle", task, res, ref, unit, False, "mittel", {"op": op})


def _logik_alter(rng: random.Random, item_id: str) -> Item:
    a_name, b_name = rng.sample(NAMEN, 2)
    b = rng.randint(4, 30)
    k = rng.randint(2, 4)
    t = rng.randint(1, 10)
    a = k * b
    s = a + b + 2 * t
    ask_a = rng.random() < 0.5
    ask = a_name if ask_a else b_name
    task = (
        f"{a_name} ist heute {k} Mal so alt wie {b_name}. In {t} Jahren beträgt die Summe "
        f"ihrer Alter {s} Jahre. Wie alt ist {ask} heute?"
    )
    ref = (
        f"Heute: {k}·b + b = {s} − 2·{t} = {s - 2 * t}, also b = {b} (Alter von {b_name}); "
        f"{a_name} ist {k} · {b} = {a}."
    )
    return _number_item(
        item_id,
        "logik",
        task,
        Fraction(a if ask_a else b),
        ref,
        "Jahre",
        False,
        "schwer",
        {"variant": "alter"},
    )


Clue = tuple[Any, ...]


def _holds(clue: Clue, pos: dict[str, int]) -> bool:
    kind = clue[0]
    if kind == "vor":
        return pos[clue[1]] < pos[clue[2]]
    if kind == "direkt":  # clue[2] kommt direkt nach clue[1]
        return pos[clue[2]] == pos[clue[1]] + 1
    if kind == "platz":
        return bool(pos[clue[1]] == clue[2])
    if kind == "nicht":
        return bool(pos[clue[1]] != clue[2])
    lo, hi = sorted((pos[clue[2]], pos[clue[3]]))  # zwischen: clue[1] zwischen clue[2], clue[3]
    return lo < pos[clue[1]] < hi


def _count_solutions(names: list[str], clues: list[Clue]) -> int:
    count = 0
    for perm in itertools.permutations(range(1, len(names) + 1)):
        pos = dict(zip(names, perm, strict=True))
        count += all(_holds(c, pos) for c in clues)
    return count


def _clue_text(c: Clue) -> str:
    kind = c[0]
    if kind == "vor":
        return f"{c[1]} kommt vor {c[2]} ins Ziel."
    if kind == "direkt":
        return f"{c[2]} kommt direkt nach {c[1]} ins Ziel."
    if kind == "platz":
        return f"{c[1]} belegt Platz {c[2]}."
    if kind == "nicht":
        return f"{c[1]} belegt nicht Platz {c[2]}."
    return f"{c[1]} kommt zwischen {c[2]} und {c[3]} ins Ziel."


def _logik_reihenfolge(rng: random.Random, item_id: str) -> Item:
    while True:
        n = rng.choice([4, 5])
        names = rng.sample(NAMEN, n)
        truth = rng.sample(names, n)  # truth[0] ist Platz 1
        pos = {nm: i + 1 for i, nm in enumerate(truth)}
        pool: list[Clue] = []
        for a, b in itertools.permutations(names, 2):
            if pos[a] < pos[b]:
                pool.append(("vor", a, b))
            if pos[b] == pos[a] + 1:
                pool.append(("direkt", a, b))
        for x, y in itertools.combinations(names, 2):
            for z in names:
                if z not in (x, y) and min(pos[x], pos[y]) < pos[z] < max(pos[x], pos[y]):
                    pool.append(("zwischen", z, x, y))
        for a in names:
            for k in range(1, n + 1):
                pool.append(("platz" if pos[a] == k else "nicht", a, k))
        rng.shuffle(pool)
        chosen: list[Clue] = []
        for c in pool:
            chosen.append(c)
            if _count_solutions(names, chosen) == 1:
                break
        for c in list(chosen):  # redundante Hinweise entfernen (minimal)
            rest = [x for x in chosen if x is not c]
            if _count_solutions(names, rest) == 1:
                chosen = rest
        direct = {c[1] for c in chosen if c[0] == "platz"}
        candidates = [nm for nm in names if nm not in direct]
        if candidates:
            break
    ask = rng.choice(candidates)
    texts = [_clue_text(c) for c in chosen]
    task = (
        f"Bei einem Lauf starten {', '.join(names[:-1])} und {names[-1]}. Es gibt keinen "
        "Gleichstand. Es gilt:\n"
        + "\n".join(f"- {x}" for x in texts)
        + f"\n\nAuf welchem Platz landet {ask}?"
    )
    ref = "Reihenfolge: " + ", ".join(f"{i + 1}. {nm}" for i, nm in enumerate(truth)) + "."
    return _number_item(
        item_id,
        "logik",
        task,
        Fraction(pos[ask]),
        ref,
        "",
        False,
        "schwer",
        {
            "variant": "reihenfolge",
            "ask": ask,
            "truth": truth,
            "clues": [list(c) for c in chosen],
        },
    )


def _logik_zahl(rng: random.Random, item_id: str) -> Item:
    x = rng.randint(3, 60)
    m = rng.randint(2, 9)
    c = rng.randint(1, 40)
    plus = rng.random() < 0.5
    if not plus and m * x <= c:
        c = rng.randint(1, m * x - 1)
    r = m * x + c if plus else m * x - c
    verb = "addiere" if plus else "subtrahiere"
    task = (
        f"Ich denke mir eine Zahl, multipliziere sie mit {m} und {verb} "
        f"danach {c}. Das Ergebnis ist {r}. Welche Zahl habe ich mir gedacht?"
    )
    ref = f"({r} {'−' if plus else '+'} {c}) / {m} = {x}."
    return _number_item(
        item_id, "logik", task, Fraction(x), ref, "", False, "mittel", {"variant": "zahl"}
    )


def _logik(rng: random.Random, item_id: str) -> Item:
    return rng.choice([_logik_alter, _logik_reihenfolge, _logik_zahl])(rng, item_id)


_BUILDERS: dict[str, Callable[[random.Random, str], Item]] = {
    "prozent": _prozent,
    "dreisatz": _dreisatz,
    "einheiten": _einheiten,
    "zinsen": _zinsen,
    "datum_frist": _datum_frist,
    "tabelle": _tabelle,
    "logik": _logik,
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
