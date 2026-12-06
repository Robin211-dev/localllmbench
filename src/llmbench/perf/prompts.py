"""Deterministischer deutscher Fülltext für Geschwindigkeitsmessungen."""

from __future__ import annotations

import random

_WORDS = tuple(
    """
Haus Baum Wasser Straße Fenster Tisch Stuhl Garten Wiese Wald Berg Tal Fluss See Meer Strand
Insel Brücke Turm Schloss Kirche Dorf Stadt Markt Platz Hof Tür Dach Keller Küche Zimmer Bett
Lampe Buch Heft Stift Papier Brief Karte Bild Spiegel Uhr Zeit Tag Nacht Morgen Abend Woche
Monat Jahr Sommer Winter Frühling Herbst Regen Schnee Wind Sturm Wolke Sonne Mond Stern Himmel
Erde Feuer Luft Stein Sand Holz Eisen Glas Wolle Seide Brot Milch Käse Butter Apfel Birne
Kirsche Traube Zitrone Kartoffel Zwiebel Suppe Kuchen Kaffee Tee Zucker Salz Pfeffer Fisch
Fleisch Ei Hund Katze Pferd Kuh Schaf Vogel Maus Fuchs Hase Bär Wolf Adler Eule Biene Käfer
Mutter Vater Kind Bruder Schwester Freund Nachbar Lehrer Arzt Bauer Händler Künstler Sänger
Maler Schüler Reisender Gast Kunde Chef Kollege gehen kommen laufen springen sitzen stehen
liegen schlafen essen trinken kochen backen lesen schreiben sprechen hören sehen fühlen denken
wissen lernen lehren spielen arbeiten ruhen suchen finden bringen nehmen geben halten öffnen
schließen bauen pflanzen ernten tragen fahren fliegen schwimmen tanzen lachen weinen warten
helfen fragen antworten erzählen erinnern vergessen beginnen enden groß klein lang kurz breit
schmal hoch tief alt jung neu schön hässlich hell dunkel warm kalt heiß kühl nass trocken laut
leise schnell langsam stark schwach leicht schwer süß sauer bitter frisch ruhig freundlich
fröhlich traurig mutig klug müde wach reich arm offen fern nah rot blau grün gelb schwarz weiß
grau braun bunt golden silbern oft selten immer niemals manchmal heute gestern morgen bald
später früher draußen drinnen oben unten links rechts vorne hinten zwischen neben über unter
durch gegen ohne während trotz wegen mit nach bei seit von zu aus für und aber oder weil denn
doch auch noch schon sehr ziemlich beinahe fast gerade wieder dann damals
""".split()  # noqa: SIM905
)

SUFFIX = "Schreibe nun eine sehr ausführliche, lange Fortsetzung dieses Textes."


def _sentence(rng: random.Random) -> str:
    n = rng.randint(6, 14)
    words = [rng.choice(_WORDS) for _ in range(n)]
    words[0] = words[0].capitalize()
    return " ".join(words) + rng.choice([".", ".", ".", "!", "?"])


def make_prompt(n_chars: int, seed: int, nonce: str) -> str:
    """Prompt mit eindeutigem Präfix (gegen Prompt-Cache), Fülltext, fester Schlussanweisung.

    Die Länge beträgt n_chars (mindestens Präfix + Schlussanweisung).
    """
    prefix = f"Notiz {nonce}: "
    target = n_chars - len(prefix) - len(SUFFIX) - 1
    rng = random.Random(seed)
    parts: list[str] = []
    total = 0
    while total < target:
        s = _sentence(rng)
        parts.append(s)
        total += len(s) + 1
    filler = " ".join(parts)[: max(target, 0)]
    return f"{prefix}{filler} {SUFFIX}"
