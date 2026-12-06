"""Generator Langer Kontext (Nadel im Heuhaufen, ground truth first).

Längenstufen (Ziel-Tokens, Schätzung 3,3 Zeichen/Token für Deutsch): 2000, 4000, 8000, 16000,
28000, gleichmäßig auf die Items verteilt. `meta.chars` ist die Ziel-Länge des gesamten Prompts
(Text + Anweisung + Frage), `meta.depth` die Tiefe (in Prozent, 10-90) des antwortrelevanten Fakts.

Subtypen:
- nadel: ein Fakt („Der Zugangscode für Lager 7 lautet 4817.“) in zufälliger Tiefe.
- mehrere_nadeln: drei gleichförmige Fakten (andere Lager/Codes) als Ablenker, gefragt ist einer.
- mehrschritt: zwei Fakten müssen verknüpft werden (Person -> Projekt -> Budget bzw. Standort),
  dazu ein zweites, gleichförmiges Projekt als Ablenker.

Der Heuhaufen besteht aus Firmenmeldungen/Protokollsätzen aus Bausteinen. Sätze, die einen
Fakt-/Ablenkerwert, Namen der Nadeln oder die Schlüsselwörter (Zugangscode, Lager, Projekt,
Budget, leitet, Standort) enthalten, werden verworfen; so ist die Lösung eindeutig.
Scorer: `number` (Codes, Beträge) bzw. `exact` (Standort).
"""

# ruff: noqa: E501

from __future__ import annotations

import random
from typing import Any

from llmbench.tasks.base import ANSWER_LINE_HINT, Item

AREA = "long_context"
SUBTYPES = ["nadel", "mehrere_nadeln", "mehrschritt"]
LEVELS = [2000, 4000, 8000, 16000, 28000]
CHARS_PER_TOKEN = 3.3

# Schlüsselwörter, die nur in Nadelsätzen/Fragen vorkommen dürfen
KEYWORDS = ["Zugangscode", "Lager", "Projekt", "Budget", "leitet", "Standort"]

NEEDLE_NAMEN = ["Albers", "Brandt", "Cordes", "Dietz", "Engel", "Faber", "Gruber", "Hartmann"]
HAY_NAMEN = ["Meier", "Schulte", "Vogt", "Wendt", "Yilmaz", "Zimmermann", "Krause", "Lorenz"]
PROJEKTE = ["Kranich", "Falke", "Reiher", "Sperber", "Bussard", "Habicht", "Milan", "Uhu"]
STAEDTE = ["Kassel", "Rostock", "Passau", "Trier", "Erfurt", "Bremen", "Ulm", "Jena", "Flensburg"]

ABTEILUNGEN = [
    "Einkauf", "Vertrieb", "Buchhaltung", "Personalwesen", "Qualitätssicherung", "Versand",
    "Wartung", "IT-Betrieb", "Kundendienst", "Fertigung", "Marketing", "Controlling",
]  # fmt: skip
THEMEN = [
    "Arbeitssicherheit", "Energieeinsparung", "Lieferantenbewertung", "Urlaubsplanung",
    "Datensicherung", "Fuhrparkverwaltung", "Weiterbildung", "Reklamationsbearbeitung",
    "Brandschutz", "Verpackungsmaterial", "Rechnungsprüfung", "Schichtplanung",
]  # fmt: skip
ANLAGEN = [
    "Presse",
    "Förderband",
    "Kompressor",
    "Lackierstraße",
    "Schneidanlage",
    "Verpackungslinie",
]
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag"]
MONATE = [
    "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
    "Oktober", "November", "Dezember",
]  # fmt: skip
QUARTALE = ["ersten Quartal", "zweiten Quartal", "dritten Quartal", "vierten Quartal"]

TEMPLATES = [
    "Die Abteilung {abt} meldet für den {monat} insgesamt {n} bearbeitete Vorgänge.",
    "Im Protokoll vom {wt} hielt {name} fest, dass die Abstimmung zu {thema} verschoben wird.",
    "Die Geschäftsführung bedankt sich bei allen Beschäftigten der Abteilung {abt} für den "
    "Einsatz im {quartal}.",
    "Laut {name} liegt die Auslastung der Anlage „{anl}“ aktuell bei {p} Prozent.",
    "Die nächste Wartung der Anlage „{anl}“ ist für {wt} um {h} Uhr vorgesehen.",
    "Bei der Inventur wurden {n} Positionen geprüft; Abweichungen traten nur vereinzelt auf.",
    "Das Gremium nahm den Bericht zu {thema} zur Kenntnis und verzichtete auf Rückfragen.",
    "Die Kantine bietet ab {monat} zusätzlich ein vegetarisches Tagesgericht an.",
    "{name} aus der Abteilung {abt} führt am {wt} eine Schulung zu {thema} durch.",
    "Der Betriebsrat regte an, die Pausenregelung im Bereich {abt} noch einmal zu überprüfen.",
    "Der Krankenstand lag im {quartal} bei {ks} Prozent und damit im üblichen Rahmen.",
    "Die Lieferung von {n} Paletten ist laut Spedition planmäßig eingetroffen.",
    "Zum Thema {thema} liegen derzeit keine neuen Erkenntnisse vor; {name} berichtet später.",
    "Der Vertrieb verzeichnete im {quartal} {n} Anfragen von Neukunden.",
    "Die Anlage „{anl}“ wurde am {wt} planmäßig angehalten und nach {h} Stunden wieder gestartet.",
    "Die Rechnungsprüfung für den {monat} wurde von {name} abgeschlossen; offene Posten gab es kaum.",
    "Die Mitarbeitenden der Abteilung {abt} erhielten Zugang zu einer neuen Schulungsplattform.",
    "Im Bereich {abt} wurden {n} Überstunden gemeldet, überwiegend wegen saisonaler Spitzen.",
    "Das Protokoll hält ferner fest, dass die Beleuchtung im Treppenhaus erneuert werden soll.",
    "{name} bat darum, Rückmeldungen zu {thema} bis zum {wt} schriftlich einzureichen.",
    "Die Abteilung {abt} bleibt wegen einer Betriebsversammlung am {wt} nachmittags geschlossen.",
    "Für {thema} wurde ein Arbeitskreis eingerichtet, der im {monat} erstmals tagen soll.",
    "Die Auswertung der Kundenzufriedenheit ergab {p} Prozent positive Rückmeldungen.",
    "Der Fuhrpark hat im {monat} rund {n} Kilometer zurückgelegt, ohne nennenswerte Zwischenfälle.",
]


def _fill(rng: random.Random, tpl: str) -> str:
    n = rng.randint(12, 2999)
    n_txt = f"{n:,}".replace(",", ".")
    return tpl.format(
        abt=rng.choice(ABTEILUNGEN),
        monat=rng.choice(MONATE),
        n=n_txt,
        wt=rng.choice(WOCHENTAGE),
        name=rng.choice(HAY_NAMEN),
        thema=rng.choice(THEMEN),
        quartal=rng.choice(QUARTALE),
        anl=rng.choice(ANLAGEN),
        p=rng.randint(55, 97),
        ks=rng.randint(3, 8),
        h=rng.randint(6, 20),
    )


def _hay_sentence(rng: random.Random, forbidden: list[str]) -> str:
    while True:
        s = _fill(rng, rng.choice(TEMPLATES))
        if not any(f in s for f in forbidden):
            return s


def _eur(k: int) -> str:
    return f"{k:,}".replace(",", ".")


def _insert(sentences: list[str], placed: list[tuple[int, str]]) -> None:
    """Fügt (Tiefe in %, Satz) an den entsprechenden Positionen ein (von hinten nach vorn)."""
    base = len(sentences)
    for depth, sent in sorted(placed, key=lambda p: p[0], reverse=True):
        sentences.insert(round(depth / 100 * base), sent)


def _paragraphs(rng: random.Random, sentences: list[str]) -> str:
    out: list[str] = []
    i = 0
    while i < len(sentences):
        k = rng.randint(3, 6)
        out.append(" ".join(sentences[i : i + k]))
        i += k
    return "\n\n".join(out)


def _generate_one(seed: int, i: int) -> Item:
    rng = random.Random(seed * 100_003 + i)
    tokens = LEVELS[i % len(LEVELS)]
    sub = SUBTYPES[(i + i // len(LEVELS)) % len(SUBTYPES)]
    chars = round(tokens * CHARS_PER_TOKEN)
    meta: dict[str, Any] = {"target_tokens": tokens, "chars": chars}
    forbidden: list[str] = list(KEYWORDS) + NEEDLE_NAMEN + PROJEKTE + STAEDTE
    placed: list[tuple[int, str]] = []
    distractors: list[str]

    if sub in ("nadel", "mehrere_nadeln"):
        n_nadeln = 1 if sub == "nadel" else 3
        nummern = rng.sample(range(1, 13), n_nadeln)
        codes = rng.sample(range(1000, 10000), n_nadeln + 1)
        ziel = 0 if sub == "nadel" else rng.randrange(n_nadeln)
        forbidden += [str(c) for c in codes]
        for nr, code in zip(nummern, codes, strict=False):
            placed.append((rng.randint(10, 90), f"Der Zugangscode für Lager {nr} lautet {code}."))
        depth = placed[ziel][0]
        answer = str(codes[ziel])
        if sub == "nadel":
            distractors = [str(codes[1])]  # nicht im Text
        else:
            distractors = [str(c) for k, c in enumerate(codes[:n_nadeln]) if k != ziel]
        question = f"Wie lautet der Zugangscode für Lager {nummern[ziel]}?"
        spec: dict[str, Any] = {"target": float(answer), "abs_tol": 0.0}
        scorer = "number"
        reference = f"Der gesuchte Zugangscode lautet {answer}.\nAntwort: {answer}"
        meta["facts"] = [s for _, s in placed]
    else:
        namen = rng.sample(NEEDLE_NAMEN, 2)
        projekte = rng.sample(PROJEKTE, 2)
        anreden = [rng.choice(["Frau", "Herr"]) for _ in range(2)]
        by_city = (i // len(LEVELS) + seed) % 2 == 1
        if by_city:
            städte = rng.sample(STAEDTE, 2)
            vals = städte
            facts = [
                f"Das Projekt {p} wird am Standort {s} durchgeführt."
                for p, s in zip(projekte, städte, strict=True)
            ]
            question = (
                f"An welchem Standort wird das Projekt durchgeführt, das {anreden[0]} "
                f"{namen[0]} leitet?"
            )
            answer = städte[0]
            distractors = [städte[1]]
            spec = {"targets": [answer], "fold_umlauts": True}
            scorer = "exact"
            reference = f"Gesucht ist das Projekt {projekte[0]}.\nAntwort: {answer}"
        else:
            budgets = rng.sample(range(20, 990), 2)
            vals = [f"{_eur(b * 1000)} €" for b in budgets]
            forbidden += [_eur(b * 1000) for b in budgets] + [str(b * 1000) for b in budgets]
            facts = [
                f"Das Projekt {p} hat ein Budget von {v}."
                for p, v in zip(projekte, vals, strict=True)
            ]
            question = f"Welches Budget hat das Projekt, das {anreden[0]} {namen[0]} leitet?"
            answer = vals[0]
            distractors = [vals[1]]
            spec = {"target": float(budgets[0] * 1000), "abs_tol": 0.0}
            scorer = "number"
            reference = f"Gesucht ist das Projekt {projekte[0]}.\nAntwort: {answer}"
        links = [
            f"{a} {nm} leitet das Projekt {p}."
            for a, nm, p in zip(anreden, namen, projekte, strict=True)
        ]
        d_ziel = rng.randint(10, 90)
        placed = [
            (rng.randint(10, 90), links[0]),
            (d_ziel, facts[0]),
            (rng.randint(10, 90), links[1]),
            (rng.randint(10, 90), facts[1]),
        ]
        depth = d_ziel
        meta["facts"] = [s for _, s in placed]

    tail = f"\n\nFrage: {question}\n\n{ANSWER_LINE_HINT}"
    intro = "Lies den folgenden Text aufmerksam und beantworte danach die Frage dazu.\n\nText:\n\n"
    budget_chars = chars - len(intro) - len(tail) - sum(len(s) + 1 for _, s in placed)
    sentences: list[str] = []
    total = 0
    while total < budget_chars:
        s = _hay_sentence(rng, forbidden)
        sentences.append(s)
        total += len(s) + 1
    _insert(sentences, placed)
    text = _paragraphs(rng, sentences)
    prompt = f"{intro}{text}{tail}"

    meta.update(depth=depth, distractors=distractors, answer=answer)
    return Item(
        id=f"{AREA}/{sub}/{seed}-{i}",
        area=AREA,
        subtype=sub,
        prompt=prompt,
        scorer=scorer,
        spec=spec,
        reference=reference,
        difficulty="leicht" if tokens <= 4000 else ("mittel" if tokens <= 8000 else "schwer"),
        meta=meta,
    )


def generate(seed: int, n: int) -> list[Item]:
    return [_generate_one(seed, i) for i in range(n)]
