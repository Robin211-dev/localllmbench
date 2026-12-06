"""Generator Klassifikation & Routing (Scorer `label`).

Ground truth first: erst das Label, dann ein Text aus Bausteinen, dessen Signale
das Label eindeutig festlegen. Alle Bausteine sind selbst geschrieben.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from llmbench.tasks.base import ANSWER_LINE_HINT, Item

AREA = "classification"

NAMES = [
    "Anna Becker",
    "Jonas Keller",
    "Lea Hoffmann",
    "Markus Vogel",
    "Sabine Roth",
    "Tobias Lang",
    "Clara Neumann",
    "Felix Brandt",
    "Miriam Schulte",
    "Peter Winter",
    "Nadine Krüger",
    "Stefan Albrecht",
    "Julia Engel",
    "Daniel Fuchs",
    "Katrin Maier",
    "Oliver Seidel",
    "Laura Pohl",
    "Henrik Busch",
    "Sandra Ziegler",
    "Ralf Dietrich",
    "Birgit Arnold",
    "Moritz Graf",
    "Elena Jansen",
    "Thomas Berger",
]

GREETINGS = [
    "Guten Tag,",
    "Hallo,",
    "Sehr geehrte Damen und Herren,",
    "Guten Morgen,",
    "Hallo zusammen,",
    "Sehr geehrtes Team,",
]

CLOSINGS = ["Mit freundlichen Grüßen", "Viele Grüße", "Freundliche Grüße", "Beste Grüße"]

# Neutrale Füllsätze: tragen für keines der Labels ein Signal.
FILLERS = [
    "Meine Kundennummer lautet {num}.",
    "Bitte antworten Sie mir per E-Mail.",
    "Ich nutze Ihren Service seit {jahr}.",
    "Meine Telefonnummer ist 0{phone}.",
    "Ich schreibe Ihnen von unterwegs.",
    "Ich habe dazu schon in Ihren Hilfeseiten nachgelesen.",
]


def _filler(rng: random.Random) -> str:
    return rng.choice(FILLERS).format(
        num=rng.randint(100000, 999999),
        jahr=rng.randint(2012, 2023),
        phone=rng.randint(1510000000, 1799999999),
    )


def _mail(rng: random.Random, body: list[str], with_filler: bool = True) -> str:
    parts = [rng.choice(GREETINGS)]
    sentences = list(body)
    if with_filler and rng.random() < 0.7:
        sentences.insert(rng.randint(1, len(sentences)), _filler(rng))
    parts.append(" ".join(sentences))
    parts.append(f"{rng.choice(CLOSINGS)}\n{rng.choice(NAMES)}")
    return "\n".join(parts)


# ---------- support_ticket

SUPPORT_LABELS = ["Rechnung", "Technik", "Versand", "Kündigung", "Sonstiges"]
SUPPORT_CORE: dict[str, list[str]] = {
    "Rechnung": [
        "In meiner letzten Rechnung wurde mir der Betrag doppelt berechnet.",
        "Auf der Rechnung vom letzten Monat steht ein falscher Betrag.",
        "Ich habe für meine Bestellung noch keine Rechnung erhalten.",
        "Bitte schicken Sie mir eine Kopie meiner Rechnung für die Steuererklärung.",
        "Die Mehrwertsteuer ist auf meiner Rechnung nicht korrekt ausgewiesen.",
        "Die Lastschrift von meinem Konto stimmt nicht mit dem Rechnungsbetrag überein.",
        "Ich habe eine Mahnung bekommen, obwohl ich die Rechnung bereits bezahlt habe.",
        "Die Anschrift auf meiner Rechnung ist falsch und muss geändert werden.",
        "Auf meiner Rechnung wird eine Gebühr aufgeführt, die ich nicht nachvollziehen kann.",
    ],
    "Technik": [
        "Die App stürzt nach dem Start sofort ab.",
        "Ich kann mich nicht mehr in mein Konto einloggen, das Passwort wird nicht akzeptiert.",
        "Mein Router verliert alle paar Minuten die Internetverbindung.",
        "Das Gerät lässt sich nicht mehr einschalten, obwohl der Akku geladen ist.",
        "Nach dem letzten Update zeigt der Bildschirm nur noch ein schwarzes Bild.",
        "Die Synchronisierung mit meinem Smartphone schlägt immer wieder fehl.",
        "Der Drucker wird von meinem Computer nicht mehr erkannt.",
        "Beim Öffnen der Einstellungen erscheint eine Fehlermeldung und das Programm hängt.",
        "Die Software friert beim Speichern ständig ein.",
    ],
    "Versand": [
        "Mein Paket ist laut Sendungsverfolgung seit einer Woche unterwegs und nicht angekommen.",
        "Die Lieferung wurde an eine falsche Adresse zugestellt.",
        "Der Karton kam beschädigt bei mir an.",
        "In meiner Lieferung fehlt ein Artikel.",
        "Der Paketdienst hat mich nicht angetroffen und keine Benachrichtigung hinterlassen.",
        "Ich möchte die Lieferadresse meiner Bestellung ändern, bevor sie verschickt wird.",
        "Meine Bestellung wurde bis jetzt noch nicht versendet.",
        "Das Paket wurde ohne Absprache bei einem Nachbarn abgegeben.",
        "Ich möchte den Liefertermin auf die kommende Woche verschieben.",
    ],
    "Kündigung": [
        "Hiermit kündige ich meinen Vertrag zum nächstmöglichen Zeitpunkt.",
        "Ich möchte mein Abonnement beenden und bitte um eine Kündigungsbestätigung.",
        "Bitte kündigen Sie meine Mitgliedschaft zum Monatsende.",
        "Ich möchte meinen Vertrag nicht verlängern und kündige daher zum Ende der Laufzeit.",
        "Bitte bestätigen Sie mir schriftlich die Kündigung meines Streamingabos.",
        "Ich ziehe ins Ausland und muss deshalb meinen Vertrag kündigen.",
        "Wir möchten unseren Tarif zum Jahresende kündigen, bitte bestätigen Sie den Eingang.",
        "Ich kündige hiermit fristgerecht und bitte, mein Konto danach zu schließen.",
        "Bitte nehmen Sie diese Kündigung entgegen und beenden Sie die Vertragsbeziehung.",
    ],
    "Sonstiges": [
        "Ich würde gerne wissen, ob Sie auch Geschenkgutscheine anbieten.",
        "Haben Sie an Feiertagen geöffnet?",
        "Ich möchte Ihnen ein Lob für Ihr freundliches Team aussprechen.",
        "Können Sie mir sagen, wo ich Ihre Filiale in meiner Stadt finde?",
        "Ich interessiere mich für eine Zusammenarbeit als Werbepartner.",
        "Gibt es eine Möglichkeit, Ihren Newsletter zu abonnieren?",
        "Ich suche einen Ansprechpartner für Presseanfragen.",
        "Ich habe einen Vorschlag für ein neues Produkt in Ihrem Sortiment.",
        "Bieten Sie Rabatte für Schulklassen an?",
    ],
}


def _support(rng: random.Random, label: str) -> str:
    return _mail(rng, [rng.choice(SUPPORT_CORE[label])])


def _support_prompt(text: str) -> str:
    return (
        "Ordne die folgende Kundennachricht genau einer Kategorie zu.\n"
        f"Erlaubte Labels: {', '.join(SUPPORT_LABELS)}\n\n"
        f"Nachricht:\n{text}\n\n{ANSWER_LINE_HINT}"
    )


# ---------- beschwerde_dringlichkeit

DRING_LABELS = ["niedrig", "mittel", "hoch"]
DRING_PROBLEMS = [
    "Die gelieferte Kaffeemaschine hat einen Kratzer am Gehäuse.",
    "In meiner Bestätigung ist mein Name falsch geschrieben.",
    "Der Newsletter kommt bei mir doppelt an.",
    "Die Bedienungsanleitung ist nur auf Englisch beigelegt.",
    "Ein Zubehörteil aus dem Lieferumfang fehlt.",
    "Die Webseite zeigt meine Adresse falsch an.",
    "Der Gutscheincode aus Ihrem Prospekt funktioniert nicht.",
    "Die Farbe des Produkts weicht vom Foto im Shop ab.",
    "Das Ladekabel ist kürzer als in der Beschreibung angegeben.",
]
DRING_SIGNALS: dict[str, list[str]] = {
    "niedrig": [
        "Es eilt überhaupt nicht, melden Sie sich einfach, wenn Sie Zeit haben.",
        "Das hat keine Eile, eine Antwort in den nächsten Wochen genügt völlig.",
        "Ich wollte es nur der Ordnung halber mitteilen, eine Rückmeldung ist nicht dringend.",
        "Von meiner Seite besteht keinerlei Zeitdruck.",
        "Es ist nur eine Kleinigkeit, ich habe keine Frist und brauche keine schnelle Antwort.",
        "Bitte kümmern Sie sich darum, wenn es Ihnen zeitlich passt, ich habe keine Eile.",
        "Lassen Sie sich ruhig Zeit, mir pressiert es nicht.",
        "Ein Rückruf im Laufe des nächsten Monats wäre völlig ausreichend.",
    ],
    "mittel": [
        "Ich hätte gern innerhalb der nächsten Woche eine Lösung.",
        "Bitte melden Sie sich in den kommenden zwei bis drei Tagen bei mir.",
        "Eine Klärung bis Ende dieser Woche wäre mir wichtig.",
        "Ich bitte um eine Antwort innerhalb von fünf Werktagen.",
        "Es wäre gut, wenn das in den nächsten Tagen erledigt würde.",
        "Bis zum Wochenende sollte das Anliegen geklärt sein.",
        "Ich erwarte eine Lösung innerhalb der nächsten drei Werktage.",
        "Bitte antworten Sie mir in den nächsten Tagen, es muss aber nicht heute sein.",
    ],
    "hoch": [
        "Das ist ein Notfall, ich benötige noch heute eine Lösung.",
        "Die Frist läuft in zwei Stunden ab, bitte reagieren Sie sofort.",
        "Es ist äußerst dringend, ich brauche bis spätestens heute Abend eine Antwort.",
        "Bitte rufen Sie mich umgehend zurück, morgen früh ist es bereits zu spät.",
        "Ich brauche das unbedingt noch heute, denn morgen früh beginnt meine Präsentation.",
        "Das duldet keinen Aufschub, bitte melden Sie sich innerhalb der nächsten Stunde.",
        "Dringend! Ohne eine Lösung noch heute entsteht mir ein erheblicher Schaden.",
        "Ich benötige sofort eine Rückmeldung, die Sache ist sehr eilig.",
    ],
}


def _dring(rng: random.Random, label: str) -> str:
    body = [rng.choice(DRING_PROBLEMS), rng.choice(DRING_SIGNALS[label])]
    return _mail(rng, body)


def _dring_prompt(text: str) -> str:
    return (
        "Bewerte die Dringlichkeit der folgenden Kundenbeschwerde "
        "(niedrig: keine Eile; mittel: Antwort innerhalb einiger Tage gewünscht; "
        "hoch: sofortige Reaktion nötig).\n"
        f"Erlaubte Labels: {', '.join(DRING_LABELS)}\n\n"
        f"Beschwerde:\n{text}\n\n{ANSWER_LINE_HINT}"
    )


# ---------- intent

INTENT_LABELS = ["Termin_buchen", "Termin_absagen", "Auskunft", "Beschwerde"]
DAYS = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag"]
TIMES = ["8 Uhr", "9:30 Uhr", "11 Uhr", "13 Uhr", "14:30 Uhr", "16 Uhr", "17:15 Uhr"]
SERVICES = [
    "einen Haarschnitt",
    "eine Zahnreinigung",
    "ein Beratungsgespräch",
    "einen Reifenwechsel",
    "eine Massage",
    "eine Inspektion",
    "eine Augenuntersuchung",
]
INTENT_CORE: dict[str, list[str]] = {
    "Termin_buchen": [
        "Ich hätte gern einen Termin für {svc} am {day}.",
        "Haben Sie am {day} noch einen freien Termin für {svc}?",
        "Ich möchte einen Termin für {svc} buchen, am liebsten am {day} gegen {time}.",
        "Bitte tragen Sie mich für {svc} am {day} um {time} ein.",
        "Können Sie mir einen Termin für {svc} anbieten? Mir passt der {day} gut.",
        "Ich würde gern einen neuen Termin für {svc} vereinbaren.",
        "Ist es möglich, einen Termin für {svc} in der kommenden Woche zu reservieren?",
        "Ich brauche einen Termin für {svc}, idealerweise am {day} um {time}.",
    ],
    "Termin_absagen": [
        "Ich muss meinen Termin am {day} um {time} leider absagen.",
        "Bitte stornieren Sie meinen Termin am {day}.",
        "Ich kann den Termin am {day} nicht wahrnehmen und sage ihn hiermit ab.",
        "Leider ist mir etwas dazwischengekommen, bitte streichen Sie meinen Termin am {day}.",
        "Hiermit sage ich meinen Termin am {day} um {time} ab.",
        "Ich bin krank und muss meinen Termin am {day} absagen.",
        "Mein Termin am {day} um {time} entfällt, bitte löschen Sie ihn aus Ihrem Kalender.",
        "Bitte nehmen Sie mich von der Terminliste für {day} herunter, ich komme nicht.",
    ],
    "Auskunft": [
        "Wie lauten Ihre Öffnungszeiten am {day}?",
        "Welche Zahlungsmethoden akzeptieren Sie?",
        "Wo kann ich bei Ihnen parken?",
        "Ist Ihre Einrichtung barrierefrei zugänglich?",
        "Welche Leistungen gehören zu Ihrem Angebot?",
        "Gibt es bei Ihnen einen Kundenparkplatz?",
        "Könnten Sie mir bitte Ihre Adresse und Telefonnummer mitteilen?",
        "Verkaufen Sie auch Geschenkgutscheine?",
    ],
    "Beschwerde": [
        "Ich beschwere mich über die extrem lange Wartezeit bei meinem letzten Besuch.",
        "Ihr Mitarbeiter war bei meinem letzten Besuch unfreundlich, das ist nicht akzeptabel.",
        "Ich bin mit der Leistung sehr unzufrieden und verlange eine Stellungnahme.",
        "Das Ergebnis entspricht nicht dem, was mir versprochen wurde, das ärgert mich.",
        "Ich möchte mich offiziell über das Verhalten Ihres Personals beschweren.",
        "Mir wurde mehr berechnet als vereinbart, darüber bin ich verärgert.",
        "Die Räumlichkeiten waren schmutzig, das ist eine Zumutung.",
        "Ich bin enttäuscht: Man hat mich ohne Erklärung eine Stunde warten lassen.",
    ],
}


def _intent(rng: random.Random, label: str) -> str:
    core = rng.choice(INTENT_CORE[label]).format(
        svc=rng.choice(SERVICES), day=rng.choice(DAYS), time=rng.choice(TIMES)
    )
    return _mail(rng, [core], with_filler=False)


def _intent_prompt(text: str) -> str:
    return (
        "Welche Absicht verfolgt die Person in der folgenden Nachricht an einen Dienstleister?\n"
        f"Erlaubte Labels: {', '.join(INTENT_LABELS)}\n\n"
        f"Nachricht:\n{text}\n\n{ANSWER_LINE_HINT}"
    )


# ---------- stimmung

STIMMUNG_LABELS = ["positiv", "neutral", "negativ"]
# (Nominativ mit Artikel, Akkusativ, Dativ)
OBJEKTE = [
    ("Das Hotel", "das Hotel", "dem Hotel"),
    ("Der Kopfhörer", "den Kopfhörer", "dem Kopfhörer"),
    ("Die Kaffeemaschine", "die Kaffeemaschine", "der Kaffeemaschine"),
    ("Das Restaurant", "das Restaurant", "dem Restaurant"),
    ("Der Kurs", "den Kurs", "dem Kurs"),
    ("Die Jacke", "die Jacke", "der Jacke"),
    ("Der Staubsauger", "den Staubsauger", "dem Staubsauger"),
    ("Das Buch", "das Buch", "dem Buch"),
]
STIMMUNG_CORE: dict[str, list[str]] = {
    "positiv": [
        "{N} ist ausgezeichnet, ich bin rundum begeistert.",
        "Ich bin sehr zufrieden mit {D}, es ist einfach großartig.",
        "Ich kann {A} uneingeschränkt weiterempfehlen, es hat meine Erwartungen übertroffen.",
        "{N} hat mich positiv überrascht und macht mir jeden Tag Freude.",
        "Was für eine tolle Entscheidung: {N} ist genau, was ich gesucht habe.",
        "Ich liebe {A}, die Qualität ist erstklassig.",
        "Besser geht es kaum: {N} ist fantastisch und jeden Cent wert.",
        "{N} ist wunderbar, ich bin restlos überzeugt und sehr froh darüber.",
    ],
    "neutral": [
        "{N} wurde am Mittwoch geliefert.",
        "Ich habe {A} vor drei Wochen genutzt.",
        "{N} entspricht der Beschreibung auf der Webseite.",
        "Ich habe mich über {A} informiert und die technischen Daten gelesen.",
        "Ich habe {A} am Wochenende zum ersten Mal verwendet, ein Urteil bilde ich mir noch nicht.",
        "Zu {D} habe ich weder etwas Positives noch etwas Negatives zu sagen.",
        "{N} befindet sich seit dem Frühjahr in meinem Besitz, mehr gibt es nicht zu berichten.",
        "{N} hat die üblichen Maße und ist in zwei Varianten erhältlich.",
    ],
    "negativ": [
        "{N} ist eine Enttäuschung, ich bin sehr unzufrieden.",
        "Ich bin maßlos enttäuscht von {D}, es ist schlecht verarbeitet.",
        "Von {D} kann ich nur abraten, es hat meine Erwartungen nicht erfüllt.",
        "{N} ist miserabel, das Geld hätte ich mir sparen können.",
        "Ich ärgere mich über {A}, die Qualität ist katastrophal.",
        "Leider ist {N} ein Reinfall und ich bereue es sehr.",
        "{N} ist furchtbar, ich bin völlig frustriert.",
        "Ich würde {A} nie wieder nehmen, es war eine echte Zumutung.",
    ],
}
STIMMUNG_EXTRA: dict[str, list[str]] = {
    "positiv": ["Gerne wieder!", "Absolut empfehlenswert.", "Ich bin begeistert.", "Top!"],
    "neutral": [
        "Mehr kann ich dazu im Moment nicht sagen.",
        "Das war meine Erfahrung.",
        "Ich gebe nur wieder, was ich erlebt habe.",
        "Weitere Angaben habe ich nicht.",
    ],
    "negativ": ["Nie wieder.", "Ich rate dringend ab.", "Sehr schade.", "Ich bin verärgert."],
}


def _stimmung(rng: random.Random, label: str) -> str:
    n, a, d = rng.choice(OBJEKTE)
    core = rng.choice(STIMMUNG_CORE[label]).format(N=n, A=a, D=d)
    if rng.random() < 0.6:
        core = f"{core} {rng.choice(STIMMUNG_EXTRA[label])}"
    return f"Rezension von {rng.choice(NAMES)}: „{core}“"


def _stimmung_prompt(text: str) -> str:
    return (
        "Bestimme die Stimmung der folgenden Kundenrezension.\n"
        f"Erlaubte Labels: {', '.join(STIMMUNG_LABELS)}\n\n"
        f"Rezension:\n{text}\n\n{ANSWER_LINE_HINT}"
    )


# --------------------------------------------------------------------------- Zusammenbau


@dataclass(frozen=True)
class _Sub:
    name: str
    labels: list[str]
    text: Callable[[random.Random, str], str]
    prompt: Callable[[str], str]
    difficulty: str


SUBTYPES = [
    _Sub("support_ticket", SUPPORT_LABELS, _support, _support_prompt, "leicht"),
    _Sub("beschwerde_dringlichkeit", DRING_LABELS, _dring, _dring_prompt, "mittel"),
    _Sub("intent", INTENT_LABELS, _intent, _intent_prompt, "leicht"),
    _Sub("stimmung", STIMMUNG_LABELS, _stimmung, _stimmung_prompt, "leicht"),
]


def _make(sub: _Sub, rng: random.Random, label: str, item_id: str) -> Item:
    text = sub.text(rng, label)
    return Item(
        id=item_id,
        area=AREA,
        subtype=sub.name,
        prompt=sub.prompt(text),
        scorer="label",
        spec={"labels": list(sub.labels), "target": label},
        reference=f"Antwort: {label}",
        source="generator",
        difficulty=sub.difficulty,
        meta={"label": label},
    )


def generate(seed: int, n: int) -> list[Item]:
    """Deterministisch für (seed, n); Subtypen reihum, Labels je Subtyp ausbalanciert."""
    rng = random.Random(f"classification:{seed}")
    queues: dict[str, list[str]] = {s.name: [] for s in SUBTYPES}
    seen: set[str] = set()
    items: list[Item] = []
    for i in range(n):
        sub = SUBTYPES[i % len(SUBTYPES)]
        queue = queues[sub.name]
        if not queue:
            queue.extend(rng.sample(sub.labels, len(sub.labels)))
        label = queue.pop()
        for _ in range(200):
            item = _make(sub, rng, label, f"{AREA}/{sub.name}/{seed}-{i}")
            h = item.content_hash()
            if h not in seen:
                seen.add(h)
                items.append(item)
                break
        else:  # pragma: no cover - Bausteinraum ist groß genug
            raise RuntimeError(f"Keine eindeutige Variante für {sub.name}")
    return items
