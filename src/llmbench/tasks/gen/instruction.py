"""Generator Instruction Following (Scorer `ifeval_rules`).

Je Item ein Alltagsthema und 2 bis 3 gleichzeitig erfüllbare formale Regeln. Die
Referenz wird programmatisch aus Satzbausteinen konstruiert und danach mit dem
Scorer geprüft; misslingt das, wird die Kombination verworfen.
"""

from __future__ import annotations

import random
import re
from typing import Any

from llmbench.scorers.base import Verdict
from llmbench.scorers.ifeval_rules import count_words
from llmbench.tasks.base import Item

AREA = "instruction"

TOPICS = [
    "Kaffee am Morgen",
    "Radfahren in der Stadt",
    "Ein Besuch beim Zahnarzt",
    "Der Wochenendeinkauf",
    "Gemüse im eigenen Garten",
    "Eine lange Zugfahrt",
    "Der erste Schultag",
    "Ein Regentag zu Hause",
    "Kochen für Gäste",
    "Spazierengehen im Wald",
    "Ein Umzug in eine neue Wohnung",
    "Der Weg zur Arbeit",
    "Ein Geburtstagsfest",
    "Mülltrennung im Alltag",
    "Ein Abend mit Brettspielen",
    "Das Frühstück am Sonntag",
    "Eine Wanderung in den Bergen",
    "Der Besuch auf dem Wochenmarkt",
    "Ein Handwerker im Haus",
    "Das Wetter im Herbst",
    "Wäsche waschen und aufhängen",
    "Ein Picknick im Park",
    "Die Fahrt mit dem Bus",
    "Hausaufgaben am Nachmittag",
    "Ein Konzert unter freiem Himmel",
    "Der Urlaub am Meer",
    "Ein kaputter Wasserhahn",
    "Die Suche nach dem Schlüssel",
    "Backen mit Kindern",
    "Ein Film am Abend",
    "Sparen im Haushalt",
    "Das Leben mit einem Hund",
    "Eine Katze auf der Fensterbank",
    "Der Winter und das Schneeschippen",
    "Lesen vor dem Einschlafen",
    "Die Arbeit im Homeoffice",
    "Ein Spielplatz im Sommer",
    "Der Besuch bei den Großeltern",
    "Das Putzen am Samstag",
    "Ein Ausflug mit dem Zug",
    "Pünktlichkeit im Alltag",
    "Ein Gespräch mit den Nachbarn",
    "Das Grillen im Sommer",
    "Der Gang zur Bibliothek",
    "Eine Radtour am See",
    "Ein Tag auf dem Campingplatz",
]

# Allgemeine Satzbausteine; {t} ist das Thema.
POOL = [
    "Zum Thema „{t}“ lassen sich ein paar Gedanken festhalten.",
    "Viele Menschen beschäftigen sich im Alltag damit.",
    "Am Anfang braucht man etwas Geduld.",
    "Mit der Zeit entwickelt jeder seine eigene Routine.",
    "Kleine Schritte führen oft zum Ziel.",
    "Gespräche mit Freunden geben neue Ideen.",
    "Auch das Wetter kann dabei eine Rolle spielen.",
    "Wer plant, spart am Ende Zeit und Nerven.",
    "Manchmal hilft ein Blick in ein Buch oder ins Netz.",
    "Jeder Tag bringt neue Erfahrungen.",
    "Es lohnt sich, regelmäßig kurz innezuhalten.",
    "Am Ende zählt vor allem, dass es Freude macht.",
    "Ein bisschen Neugier schadet nie.",
    "Dabei hilft es, den eigenen Rhythmus zu finden.",
    "Zusammen mit der Familie macht vieles mehr Spaß.",
    "Ein fester Termin im Kalender verhindert, dass man es vergisst.",
    "Ohne Druck gelingt das meistens besser.",
    "Nach einer Weile wird es zur Gewohnheit.",
    "Wichtig ist, dass man dabei ehrlich zu sich selbst bleibt.",
    "Oft reicht schon eine halbe Stunde pro Tag.",
]

INCL_WORDS = [
    "Zeit",
    "Geduld",
    "Planung",
    "Freunde",
    "Ruhe",
    "Erfahrung",
    "Spaß",
    "Gesundheit",
    "Wetter",
    "Ordnung",
    "Musik",
    "Geld",
]
EXCL_WORDS = ["sehr", "immer", "wichtig", "einfach", "gut", "oft", "viele", "nie"]
NO_CHARS = list("qxyjvkzw")
PREFIXES = ["Hallo zusammen!", "Guten Tag!", "Willkommen!", "Liebe Leserinnen und Leser!"]
SUFFIXES = [
    "Vielen Dank fürs Lesen.",
    "Das war schon alles.",
    "Viel Spaß dabei!",
    "Bis zum nächsten Mal.",
]

KINDS = [
    "max_words",
    "exact_bullets",
    "must_include",
    "must_exclude",
    "starts_with",
    "ends_with",
    "no_char",
    "paragraphs",
    "max_sentences",
]


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE) is not None


def _quote_list(words: list[str]) -> str:
    q = [f"„{w}“" for w in words]
    return q[0] if len(q) == 1 else " und ".join(q)


def _describe(rule: dict[str, Any]) -> str:
    t = rule["type"]
    if t == "max_words":
        return f"Der Text darf höchstens {rule['n']} Wörter enthalten."
    if t == "exact_bullets":
        return (
            f"Der Text besteht aus genau {rule['n']} Aufzählungspunkten; "
            "jeder Punkt steht in einer eigenen Zeile und beginnt mit „- “."
        )
    if t in ("must_include", "must_exclude"):
        words = rule["words"]
        obj = (
            f"das Wort {_quote_list(words)}"
            if len(words) == 1
            else (f"die Wörter {_quote_list(words)}")
        )
        if t == "must_include":
            return f"Der Text muss {obj} enthalten."
        return f"Der Text darf {obj} nicht enthalten."
    if t == "starts_with":
        return f"Der Text muss genau mit „{rule['text']}“ beginnen."
    if t == "ends_with":
        return f"Der Text muss genau mit „{rule['text']}“ enden."
    if t == "no_char":
        return (
            f"Der Buchstabe „{rule['char']}“ (klein geschrieben) darf im Text nirgends vorkommen."
        )
    if t == "paragraphs":
        return f"Der Text besteht aus genau {rule['n']} Absätzen, getrennt durch eine Leerzeile."
    if t == "max_sentences":
        return f"Der Text besteht aus höchstens {rule['n']} Sätzen."
    raise ValueError(t)  # pragma: no cover


def _build(rng: random.Random, topic: str) -> tuple[list[dict[str, Any]], str] | None:
    """Wählt Regeln und konstruiert einen Text, der sie alle erfüllt (oder None)."""
    kinds = rng.sample(KINDS, rng.choice((2, 2, 3)))
    if "exact_bullets" in kinds and ("paragraphs" in kinds or "starts_with" in kinds):
        return None
    char = rng.choice(NO_CHARS) if "no_char" in kinds else None
    excl = rng.sample(EXCL_WORDS, rng.choice((1, 2))) if "must_exclude" in kinds else []
    incl = rng.sample(INCL_WORDS, rng.choice((1, 2))) if "must_include" in kinds else []
    prefix = rng.choice(PREFIXES) if "starts_with" in kinds else None
    suffix = rng.choice(SUFFIXES) if "ends_with" in kinds else None
    n_bullets = rng.choice((3, 4, 5)) if "exact_bullets" in kinds else 0
    n_par = rng.choice((2, 3)) if "paragraphs" in kinds else 0

    pool = [s.format(t=topic) for s in POOL]
    if char:
        pool = [s for s in pool if char not in s]
    pool = [s for s in pool if not any(_has_word(s, w) for w in excl)]

    body_k = n_bullets or (n_par + rng.randint(0, 2) if n_par else rng.randint(2, 4))
    n_pool = body_k - (1 if incl else 0)
    if n_pool < 1 or len(pool) < n_pool:
        return None
    sents = rng.sample(pool, n_pool)
    if incl:
        sents.insert(rng.randint(0, len(sents)), f"Dazu gehören {' und '.join(incl)}.")

    if n_bullets:
        text = "\n".join(f"- {s}" for s in sents)
        if suffix:
            text += f" {suffix}"
        total = n_bullets + (1 if suffix else 0)
    else:
        allsents = ([prefix] if prefix else []) + sents + ([suffix] if suffix else [])
        total = len(allsents)
        if n_par:
            base, extra = divmod(total, n_par)
            chunks, pos = [], 0
            for i in range(n_par):
                size = base + (1 if i < extra else 0)
                chunks.append(" ".join(allsents[pos : pos + size]))
                pos += size
            text = "\n\n".join(chunks)
        else:
            text = " ".join(allsents)

    rules: list[dict[str, Any]] = []
    for kind in kinds:
        if kind == "max_words":
            rules.append({"type": kind, "n": max(30, (count_words(text) + 9) // 10 * 10 + 10)})
        elif kind == "exact_bullets":
            rules.append({"type": kind, "n": n_bullets})
        elif kind == "must_include":
            rules.append({"type": kind, "words": incl})
        elif kind == "must_exclude":
            rules.append({"type": kind, "words": excl})
        elif kind == "starts_with":
            rules.append({"type": kind, "text": prefix})
        elif kind == "ends_with":
            rules.append({"type": kind, "text": suffix})
        elif kind == "no_char":
            rules.append({"type": kind, "char": char})
        elif kind == "paragraphs":
            rules.append({"type": kind, "n": n_par})
        else:
            rules.append({"type": kind, "n": max(3, total + rng.choice((0, 1, 2)))})
    return rules, text


def _item(rng: random.Random, item_id: str) -> Item | None:
    topic = rng.choice(TOPICS)
    built = _build(rng, topic)
    if built is None:
        return None
    rules, text = built
    lines = "\n".join(f"- {_describe(r)}" for r in rules)
    prompt = (
        f"Schreibe einen kurzen Text zum Thema „{topic}“.\n"
        f"Der Text muss alle folgenden Regeln gleichzeitig erfüllen:\n{lines}\n\n"
        "Gib ausschließlich den Text aus, ohne Einleitung, Erklärung oder Überschrift."
    )
    item = Item(
        id=item_id,
        area=AREA,
        subtype="kombi",
        prompt=prompt,
        scorer="ifeval_rules",
        spec={"rules": rules},
        reference=text,
        source="generator",
        difficulty="schwer" if len(rules) >= 3 else "mittel",
        meta={"topic": topic, "rule_types": [r["type"] for r in rules]},
    )
    if item.score(item.reference_output()).verdict is not Verdict.CORRECT:
        return None
    return item


def generate(seed: int, n: int) -> list[Item]:
    """Deterministisch für (seed, n)."""
    rng = random.Random(f"instruction:{seed}")
    seen: set[str] = set()
    items: list[Item] = []
    for i in range(n):
        for _ in range(500):
            item = _item(rng, f"{AREA}/kombi/{seed}-{i}")
            if item is not None and item.content_hash() not in seen:
                seen.add(item.content_hash())
                items.append(item)
                break
        else:  # pragma: no cover
            raise RuntimeError("Keine erfüllbare Regelkombination gefunden")
    return items
