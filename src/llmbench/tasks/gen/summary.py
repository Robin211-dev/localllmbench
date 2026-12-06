"""Generator Zusammenfassung (ground truth first, Scorer `key_facts`).

Zuerst werden 4-6 Fakten (Was/Wo/Wer/Betrag/Wann/Anzahl) festgelegt, danach entsteht der Text
(Pressemitteilung, Sitzungsprotokoll oder E-Mail-Verlauf, 250-450 Wörter) mit zusätzlichen,
unwichtigen Details.

spec.facts: je Schlüssel-Fakt eine Liste von Alternativen (Zahlformate, Nachname statt vollem
Namen). min_recall = 0.75, weil gute Zusammenfassungen paraphrasieren: ein einzelner Fakt darf
fehlen oder in unerwarteter Form auftreten (z. B. Zahl als Wort), ohne dass die ganze Antwort
als falsch gilt; mit der Hälfte der Fakten ist sie dagegen unbrauchbar.
spec.traps: 2-3 plausible, aber FALSCHE Werte (anderes Jahr, anderer Betrag, andere Stadt,
anderer Name, andere Anzahl), die im Text nicht vorkommen; ihre Nennung ist Halluzination.
spec.max_words entspricht der Anweisung im Prompt („höchstens N Wörter“).
"""

# ruff: noqa: E501

from __future__ import annotations

import random
from typing import Any

from llmbench.scorers.ifeval_rules import count_words
from llmbench.scorers.normalize import norm_text
from llmbench.tasks.base import Item

AREA = "summary"
KINDS = ["meldung", "protokoll", "email"]

FIRMEN = [
    "Nordwerk GmbH", "Brandt & Söhne AG", "Kellermann Technik", "Havelstahl AG",
    "Lindner Maschinenbau", "Sonnfeld Energie", "Rheintal Logistik", "Bergmann Haustechnik",
    "Altmark Foods", "Weidemann Papier",
]  # fmt: skip
STAEDTE = [
    "Kassel", "Rostock", "Passau", "Trier", "Erfurt", "Bremen", "Ulm", "Jena", "Flensburg",
    "Heilbronn", "Magdeburg", "Osnabrück", "Regensburg", "Paderborn", "Cottbus", "Gera",
]  # fmt: skip
PERSONEN = [
    ("Frau", "Anja", "Albers"), ("Herr", "Bernd", "Kowalski"), ("Frau", "Carla", "Reinhardt"),
    ("Herr", "Dieter", "Hoffmeister"), ("Frau", "Elke", "Sattler"), ("Herr", "Frank", "Wittkamp"),
    ("Frau", "Gudrun", "Pfeiffer"), ("Herr", "Holger", "Ostermann"),
    ("Frau", "Ines", "Baumgart"), ("Herr", "Jürgen", "Tiedemann"),
]  # fmt: skip
MONATE = [
    "Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
    "Oktober", "November", "Dezember",
]  # fmt: skip

# Pro Art: Fakt-Sätze im Text, Kurzsätze für die Referenz und die Was-Auswahl (Phrase, Schlüssel).
SCENARIOS: dict[str, dict[str, Any]] = {
    "meldung": {
        "was": [
            ("ein neues Logistikzentrum", "Logistikzentrum"),
            ("ein neues Schulungszentrum", "Schulungszentrum"),
            ("eine zusätzliche Produktionshalle", "Produktionshalle"),
            ("ein modernes Rechenzentrum", "Rechenzentrum"),
        ],
        "text": {
            "was": "{firma} errichtet {was_phrase}.",
            "wo": "Der Bau entsteht in {stadt}.",
            "wer": "Das Vorhaben leitet {anrede} {vn} {nn}.",
            "betrag": "Die Investition beträgt {betrag}.",
            "wann": "Die Eröffnung ist für den {datum} geplant.",
            "anzahl": "Dort sollen {anzahl} neue Arbeitsplätze entstehen.",
        },
        "ref": {
            "was": "{firma} baut {was_phrase}.",
            "wo": "Standort ist {stadt}.",
            "wer": "Leitung: {anrede} {nn}.",
            "betrag": "Investition: {betrag}.",
            "wann": "Eröffnung am {datum}.",
            "anzahl": "Geplant sind {anzahl} neue Arbeitsplätze.",
        },
        "details": [
            "Das Unternehmen wurde vor mehreren Jahrzehnten als Familienbetrieb gegründet und ist seither stetig gewachsen.",
            "Die Entscheidung fiel nach einer ausführlichen Prüfung mehrerer Alternativen im Aufsichtsrat.",
            "Auf dem Gelände stehen bereits mehrere Gebäude, die weiter genutzt werden sollen.",
            "Die Anbindung an die nahegelegene Autobahn gilt als wichtiger Vorteil des Vorhabens.",
            "Anwohner wurden vorab in einer Informationsveranstaltung über den Ablauf der Bauarbeiten unterrichtet.",
            "Das Gebäude soll nach modernen Energiestandards errichtet werden und eine Photovoltaikanlage auf dem Dach erhalten.",
            "Der Betriebsrat begrüßte die Pläne ausdrücklich und bot eine enge Zusammenarbeit an.",
            "Während der Bauphase wird der Parkplatz für Besucher vorübergehend an den Rand des Geländes verlegt.",
            "Die Kantine soll im Zuge der Arbeiten ebenfalls renoviert und mit neuen Tischen ausgestattet werden.",
            "Ein Architekturbüro aus der Region hat den ersten Entwurf erstellt und dabei viel Wert auf Tageslicht gelegt.",
            "Mehrere Zulieferer haben bereits Interesse bekundet, sich in der Nähe anzusiedeln.",
            "Die Stadtverwaltung sicherte zu, die Genehmigungsverfahren zügig zu bearbeiten.",
            "In der Mitteilung wird außerdem betont, dass Nachhaltigkeit ein zentrales Anliegen des Unternehmens bleibe.",
            "Bei der Vorstellung gab es Kaffee und Gebäck, und die Beschäftigten konnten Fragen stellen.",
            "Ein kleines Modell des Gebäudes steht seit dieser Woche im Eingangsbereich der Hauptverwaltung.",
            "Die Pressestelle weist darauf hin, dass sich einzelne Details im Verlauf der Planung noch ändern können.",
            "Der Hausmeister berichtete, dass die Zufahrt für Lastwagen bereits vermessen wurde.",
            "Im Foyer hängt ein Plan, auf dem der geplante Grundriss mit bunten Markierungen eingezeichnet ist.",
            "Das Unternehmen bietet im Rahmen des Vorhabens außerdem zusätzliche Ausbildungsplätze im gewerblichen Bereich an.",
            "Für Rückfragen steht die Pressestelle zu den üblichen Geschäftszeiten per E-Mail zur Verfügung.",
        ],
    },
    "protokoll": {
        "was": [
            ("einer neuen Warenwirtschaft", "Warenwirtschaft"),
            ("eines digitalen Ticketsystems", "Ticketsystem"),
            ("einer neuen Zeiterfassung", "Zeiterfassung"),
            ("eines Dokumentenmanagementsystems", "Dokumentenmanagementsystem"),
        ],
        "text": {
            "was": "Die Arbeitsgruppe beschließt die Einführung {was_phrase} bei {firma}.",
            "wo": "Begonnen wird am Standort {stadt}.",
            "wer": "Die Verantwortung übernimmt {anrede} {vn} {nn}.",
            "betrag": "Das Budget wurde auf {betrag} festgelegt.",
            "wann": "Der Produktivstart ist für den {datum} vorgesehen.",
            "anzahl": "Geschult werden {anzahl} Mitarbeitende.",
        },
        "ref": {
            "was": "{firma} führt {was_phrase} ein.",
            "wo": "Start in {stadt}.",
            "wer": "Verantwortlich: {anrede} {nn}.",
            "betrag": "Budget: {betrag}.",
            "wann": "Produktivstart am {datum}.",
            "anzahl": "Geschult werden {anzahl} Mitarbeitende.",
        },
        "details": [
            "Die Sitzung wurde pünktlich eröffnet, und die Tagesordnung wurde ohne Änderungen genehmigt.",
            "Das Protokoll der letzten Sitzung wurde einstimmig angenommen.",
            "Zu Beginn gab es eine kurze Aussprache über die Raumbelegung im Besprechungsbereich.",
            "Die Abteilung Einkauf berichtete, dass sich die Lieferzeiten bei Büromaterial leicht verbessert haben.",
            "Es wurde angeregt, künftig ein gemeinsames Dokument für offene Fragen zu pflegen.",
            "Mehrere Teilnehmende baten darum, Unterlagen rechtzeitig vor der Sitzung zu verschicken.",
            "Die Vertreterin der Personalabteilung erinnerte an die anstehenden Mitarbeitergespräche.",
            "Über die Gestaltung des Sommerfests wurde kurz gesprochen, eine Entscheidung wurde vertagt.",
            "Der Kaffeeautomat im zweiten Stock fällt weiterhin gelegentlich aus; der Hausservice kümmert sich darum.",
            "Die Teilnehmenden einigten sich darauf, dass kurze Rückfragen weiterhin per Chat geklärt werden dürfen.",
            "Zur Frage der Dienstreisen gab es keine neuen Hinweise, die bestehende Regelung bleibt in Kraft.",
            "Die IT-Abteilung wies auf die regelmäßigen Sicherheitsupdates hin und bat um zeitnahe Neustarts der Geräte.",
            "Ein Teilnehmer schlug vor, die Sitzungen künftig mit einem festen Zeitrahmen zu versehen.",
            "Unter Verschiedenes wurde die Gestaltung des Intranets angesprochen, ohne dass ein Beschluss nötig war.",
            "Die Fahrradstellplätze vor dem Haupteingang sollen im Frühjahr neu markiert werden.",
            "Die Protokollführung wechselt nach vereinbartem Turnus zur nächsten Kollegin.",
            "Es herrschte Einigkeit, dass die bisherige Zusammenarbeit zwischen den Bereichen gut funktioniert.",
            "Eine Teilnehmerin bat darum, die Präsentationsfolien im gemeinsamen Ordner abzulegen.",
            "Die Sitzung wurde nach einer kurzen Pause fortgesetzt und verlief insgesamt sachlich.",
            "Die nächste Sitzung findet im gewohnten Rhythmus im großen Besprechungsraum statt.",
        ],
    },
    "email": {
        "was": [
            ("den neuen Industrie-Sensor", "Industrie-Sensor"),
            ("die überarbeitete Kundenplattform", "Kundenplattform"),
            ("unsere neue Wärmepumpenserie", "Wärmepumpenserie"),
            ("das Wartungsportal", "Wartungsportal"),
        ],
        "text": {
            "was": "{firma} stellt auf der Fachmesse {was_phrase} vor.",
            "wo": "Die Messe findet in {stadt} statt.",
            "wer": "Ansprechpartner am Stand ist {anrede} {vn} {nn}.",
            "betrag": "Für den Auftritt haben wir {betrag} eingeplant.",
            "wann": "Aufbau und Eröffnung sind am {datum}.",
            "anzahl": "Wir erwarten etwa {anzahl} Besucher an unserem Stand.",
        },
        "ref": {
            "was": "{firma} zeigt {was_phrase} auf der Messe.",
            "wo": "Ort: {stadt}.",
            "wer": "Ansprechpartner: {anrede} {nn}.",
            "betrag": "Budget: {betrag}.",
            "wann": "Eröffnung am {datum}.",
            "anzahl": "Erwartet werden {anzahl} Besucher.",
        },
        "details": [
            "Vielen Dank für die schnelle Rückmeldung, ich habe die Hinweise gleich an das Team weitergegeben.",
            "Die Grafikabteilung arbeitet noch an den Plakaten, die Entwürfe sehen aber schon vielversprechend aus.",
            "Ich habe außerdem nachgefragt, ob wir den Stand mit etwas mehr Licht ausstatten können.",
            "Leider war der Ansprechpartner des Veranstalters gestern nicht erreichbar, ich versuche es heute erneut.",
            "Die Give-aways sind bestellt, es handelt sich um Kugelschreiber und kleine Notizbücher mit unserem Logo.",
            "Bitte denkt daran, die Hotelzimmer rechtzeitig zu buchen, da die Auswahl in der Nähe begrenzt ist.",
            "Ich habe die Broschüren noch einmal Korrektur gelesen und zwei Tippfehler entdeckt.",
            "Falls jemand eine bessere Idee für die Standgestaltung hat, freue ich mich über Vorschläge.",
            "Die Kollegen aus dem Vertrieb möchten gern eine kleine Vorführung auf dem Stand zeigen.",
            "Das Catering am Stand organisieren wir diesmal über einen Anbieter, mit dem wir gute Erfahrungen gemacht haben.",
            "Vom Veranstalter kam ein längeres Merkblatt zu Brandschutz und Anlieferung, das ich im Anhang beifüge.",
            "Die Rollups sind gestern aus der Druckerei zurückgekommen und sehen ordentlich aus.",
            "Wir sollten uns kurz abstimmen, wer von uns die Gespräche mit der Fachpresse übernimmt.",
            "Ich bin am Donnerstag nicht im Büro, antworte aber gern kurz per Telefon.",
            "Danke noch einmal für die gute Zusammenarbeit, es macht Spaß, mit euch zu planen.",
            "Die Reisekostenabrechnung machen wir wie immer im Nachgang gemeinsam.",
            "Die Muster für die Vorführung liegen bereits im Besprechungsraum bereit.",
            "Ein Kollege hatte angeregt, zusätzlich ein kleines Gewinnspiel zu veranstalten.",
            "Bitte gebt mir kurz Bescheid, falls ihr besondere Wünsche für die Verpflegung habt.",
            "Ich melde mich, sobald es neue Informationen vom Veranstalter gibt.",
        ],
    },
}  # fmt: skip

FACT_KEYS = ["was", "wo", "wer", "betrag", "wann", "anzahl"]
MAILS = [
    ("Vertrieb", "Marketing", "Messeauftritt"),
    ("Marketing", "Vertrieb", "AW: Messeauftritt"),
    ("Geschäftsleitung", "Marketing", "AW: AW: Messeauftritt"),
]


def _n(s: str) -> str:
    return norm_text(s, fold_umlauts=True)


def _betrag(rng: random.Random) -> tuple[str, list[str]]:
    """Betrag als Anzeige-Text (mit Euro) und Liste von Alternativen (erste = im Text)."""
    if rng.random() < 0.5:
        k = rng.randint(12, 480)
        return f"{k}.000 Euro", [f"{k}.000", f"{k} 000", f"{k}000", f"{k} Tausend"]
    m = rng.randint(11, 98) / 10
    if m == int(m):
        m += 0.3
    a = f"{m:.1f}".replace(".", ",")
    mio = round(m * 1_000_000)
    full = f"{mio:,}".replace(",", ".")
    return f"{a} Millionen Euro", [f"{a} Millionen", f"{a} Mio", full, f"{a} Million"]


def _datum(rng: random.Random, year: int) -> tuple[str, list[str]]:
    d, m = rng.randint(1, 28), rng.randint(1, 12)
    return f"{d}. {MONATE[m - 1]} {year}", [
        f"{d}. {MONATE[m - 1]} {year}",
        f"{d:02d}.{m:02d}.{year}",
    ]


def _make_trap(rng: random.Random, key: str, vals: dict[str, Any]) -> str:
    """Plausibler falscher Wert zum Fakt (nicht gleich dem echten)."""
    if key == "wann":
        return str(vals["year"] + rng.choice([-3, -2, 2, 3]))
    if key == "betrag":
        return _betrag(rng)[1][0]
    if key == "wo":
        return rng.choice([s for s in STAEDTE if s != vals["stadt"]])
    if key == "wer":
        return rng.choice([p[2] for p in PERSONEN if p[2] != vals["nn"]])
    return str(vals["anzahl"] + rng.choice([-90, -40, 60, 150, 270]))


def _generate_one(seed: int, i: int) -> Item:
    rng = random.Random(seed * 100_003 + i)
    kind = KINDS[i % len(KINDS)]
    sc = SCENARIOS[kind]
    firma = rng.choice(FIRMEN)
    anrede, vn, nn = rng.choice(PERSONEN)
    was_phrase, was_key = rng.choice(sc["was"])
    stadt = rng.choice(STAEDTE)
    year = rng.choice([2026, 2027])
    datum, datum_alts = _datum(rng, year)
    betrag, betrag_alts = _betrag(rng)
    anzahl = rng.randint(40, 950)
    vals: dict[str, Any] = dict(
        firma=firma, anrede=anrede, vn=vn, nn=nn, was_phrase=was_phrase, stadt=stadt,
        datum=datum, betrag=betrag, anzahl=anzahl, year=year,
    )  # fmt: skip
    alts: dict[str, list[str]] = {
        "was": [was_key],
        "wo": [stadt],
        "wer": [nn],
        "betrag": betrag_alts,
        "wann": datum_alts,
        "anzahl": [str(anzahl)],
    }
    keys = rng.sample(FACT_KEYS, rng.randint(4, 6))
    fact_sents = {k: sc["text"][k].format(**vals) for k in keys}
    parts = {k: sc["ref"][k].format(**vals) for k in keys}

    # Details so wählen, dass der Text 250-450 Wörter hat
    details = list(sc["details"])
    rng.shuffle(details)
    target = rng.randint(290, 380)
    chosen: list[str] = []
    words = sum(count_words(s) for s in fact_sents.values()) + 25
    while words < target and details:
        d = details.pop()
        chosen.append(d)
        words += count_words(d)
    gaps: list[list[str]] = [[] for _ in range(len(keys) + 1)]
    for d in chosen:
        gaps[rng.randrange(len(gaps))].append(d)
    sentences: list[str] = list(gaps[0])
    for g, k in zip(gaps[1:], keys, strict=True):
        sentences.append(fact_sents[k])
        sentences.extend(g)

    paras: list[str] = []
    j = 0
    while j < len(sentences):
        step = rng.randint(2, 4)
        paras.append(" ".join(sentences[j : j + step]))
        j += step
    if kind == "meldung":
        text = f"Pressemitteilung: {firma}\n\n" + "\n\n".join(paras)
    elif kind == "protokoll":
        body = "\n\n".join(f"TOP {t}: {p}" for t, p in enumerate(paras, 1))
        text = f"Protokoll der Sitzung der Arbeitsgruppe bei {firma}\n\n{body}"
    else:
        cut = [0, len(paras) // 3, 2 * len(paras) // 3, len(paras)]
        blocks = []
        for m, (frm, to, subj) in enumerate(MAILS):
            ps = "\n\n".join(paras[cut[m] : cut[m + 1]])
            blocks.append(
                f"Von: {frm}\nAn: {to}\nBetreff: {subj}\n\nHallo zusammen,\n\n{ps}\n\nViele Grüße\n{frm}"
            )
        text = "\n\n---\n\n".join(blocks)

    n_words = count_words(text)
    if not 250 <= n_words <= 450:  # pragma: no cover
        raise AssertionError(f"Textlänge {n_words} Wörter außerhalb 250-450")

    reference = "Zusammenfassung: " + " ".join(parts[k] for k in keys)
    max_words = rng.choice([80, 100])
    if count_words(reference) > max_words:  # pragma: no cover
        raise AssertionError("Referenz länger als max_words")

    # Fallen: nur zu Fakten mit plausibler Alternative (nicht "was"), nicht im Text/Referenz
    cand = [k for k in keys if k != "was"]
    rng.shuffle(cand)
    hay = _n(text) + " " + _n(reference)
    traps: list[str] = []
    for k in cand[: rng.randint(2, 3)]:
        for _ in range(100):
            t = _make_trap(rng, k, vals)
            if _n(t) not in hay and t not in traps:
                traps.append(t)
                break
        else:  # pragma: no cover
            raise AssertionError(f"keine Falle für {k}")

    prompt = (
        f"Fasse den folgenden Text in höchstens {max_words} Wörtern zusammen. "
        f"Nenne die wichtigsten Fakten mit konkreten Zahlen und Namen.\n\nText:\n\n{text}"
    )
    return Item(
        id=f"{AREA}/{kind}/{seed}-{i}",
        area=AREA,
        subtype=kind,
        prompt=prompt,
        scorer="key_facts",
        spec={
            "facts": [alts[k] for k in keys],
            "traps": traps,
            "min_recall": 0.75,
            "max_words": max_words,
        },
        reference=reference,
        difficulty="mittel",
        meta={
            "words": n_words,
            "fact_keys": keys,
            "summary_parts": [parts[k] for k in keys],
            "text": text,
        },
    )


def generate(seed: int, n: int) -> list[Item]:
    return [_generate_one(seed, i) for i in range(n)]
