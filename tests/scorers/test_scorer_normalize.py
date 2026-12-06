from datetime import date

import pytest

from llmbench.scorers.normalize import extract_answer, norm_text, parse_date_de, parse_number_de


@pytest.mark.parametrize(
    ("raw", "fold", "expected"),
    [
        ("  **Rechnung**  ", False, "rechnung"),
        ("__Fett__ `code`", False, "fett code"),
        ("„Zitat“.", False, "zitat"),
        ("'Hallo!'", False, "hallo"),
        ("a   b\n\tc", False, "a b c"),
        ("STRASSE", False, "strasse"),
        ("Straße", False, "strasse"),
        ("Müller", False, "müller"),
        ("Müller", True, "mueller"),
        ("Öl Äpfel", True, "oel aepfel"),
        ("Fuß", True, "fuss"),
        ("ＡＢＣ", False, "abc"),
        ("?!.,;:", False, ""),
        ("", False, ""),
    ],
)
def test_norm_text(raw, fold, expected):
    assert norm_text(raw, fold_umlauts=fold) == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Antwort: Rechnung", "Rechnung"),
        ("**Antwort:** Rechnung", "Rechnung"),
        ("**Antwort**: Rechnung", "Rechnung"),
        ("antwort:   x  ", "x"),
        ("Überlegung\nAntwort: A\nNoch was\nAntwort: B", "B"),
        ("- Antwort: 42", "42"),
        ("Keine Marke hier", None),
        ("Meine Antwort: nicht am Zeilenanfang", None),
        ("Antwort:", ""),
        ("", None),
    ],
)
def test_extract_answer(content, expected):
    assert extract_answer(content) == expected


def test_extract_answer_custom_marker():
    assert extract_answer("Ergebnis: 5", "Ergebnis") == "5"
    assert extract_answer("Antwort: 5", "Ergebnis") is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.234,5", 1234.5),
        ("1234,5", 1234.5),
        ("1 234,5", 1234.5),
        ("1 234,5", 1234.5),
        ("1 234,5", 1234.5),
        ("-3", -3.0),
        ("−3", -3.0),
        ("12,5 %", 12.5),
        ("€ 1.234,50", 1234.5),
        ("1.234", 1234.0),
        ("1.5", 1.5),
        ("1,234", 1.234),
        ("1,234.5", 1234.5),
        ("1.234.567", 1234567.0),
        ("0.123", 0.123),
        ("42.", 42.0),
        ("+7", 7.0),
        ("ca. 3 Stück", 3.0),
        ("0", 0.0),
    ],
)
def test_parse_number_ok(raw, expected):
    assert parse_number_de(raw) == pytest.approx(expected)


@pytest.mark.parametrize(
    "raw",
    ["", "abc", "3 und 4", "1,2,3", "1.2.3", "1.234,5,6", "2026-12-06", "zwölf", "3, 4"],
)
def test_parse_number_none(raw):
    assert parse_number_de(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("6.12.2026", date(2026, 12, 6)),
        ("06.12.2026", date(2026, 12, 6)),
        ("6. Dezember 2026", date(2026, 12, 6)),
        ("6. Dez. 2026", date(2026, 12, 6)),
        ("2026-12-06", date(2026, 12, 6)),
        ("Sonntag, 6. Dezember 2026", date(2026, 12, 6)),
        ("So, 6.12.2026", date(2026, 12, 6)),
        ("15. März 2024", date(2024, 3, 15)),
        ("15. Maerz 2024", date(2024, 3, 15)),
        ("1. Januar 2000.", date(2000, 1, 1)),
        ("29.02.2024", date(2024, 2, 29)),
    ],
)
def test_parse_date_ok(raw, expected):
    assert parse_date_de(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["31.02.2026", "29.02.2025", "2026-13-01", "6. Foo 2026", "morgen", "", "6.12.", "32.1.2026"],
)
def test_parse_date_none(raw):
    assert parse_date_de(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1,5 Millionen", 1500000),
        ("2 Mrd. €", 2e9),
        ("3 Mio.", 3e6),
        ("3 mio", 3e6),
        ("4 Tsd.", 4000),
        ("5 Tausend", 5000),
        ("2 Milliarden", 2e9),
        ("1 Million", 1e6),
    ],
)
def test_parse_number_multiplier(raw, expected):
    assert parse_number_de(raw) == pytest.approx(expected)


def test_parse_number_multiplier_none():
    assert parse_number_de("Tausend Dank") is None


@pytest.mark.parametrize("raw", ["01.03.26", "1.3.26"])
def test_parse_date_two_digit_year(raw):
    assert parse_date_de(raw) == date(2026, 3, 1)


def test_parse_date_two_digit_invalid():
    assert parse_date_de("31.02.26") is None
