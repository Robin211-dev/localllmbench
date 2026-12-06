"""Normalisierung und Extraktion (Text, Antwortzeile, deutsche Zahlen und Daten)."""

from __future__ import annotations

import re
import unicodedata
from datetime import date

_EDGE = "„“”\"'‚‘’«»" + ".,;:!?"
_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def norm_text(s: str, fold_umlauts: bool = False) -> str:
    s = unicodedata.normalize("NFKC", s)
    for mark in ("**", "__", "`"):
        s = s.replace(mark, "")
    s = s.casefold()
    if fold_umlauts:
        s = s.translate(_UMLAUTS)
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(_EDGE + " ").strip()


def extract_answer(content: str, marker: str = "Antwort") -> str | None:
    """Text hinter der letzten Zeile `Antwort:` (Markdown erlaubt); sonst None."""
    pat = re.compile(rf"^[\s*_#>`-]*{re.escape(marker)}[\s*_`]*:[\s*_`]*(.*)$", re.IGNORECASE)
    found: str | None = None
    for line in content.splitlines():
        m = pat.match(line)
        if m:
            found = m.group(1).strip().rstrip("*_`").strip()
    return found


_SPACES = "    "
_NUM_TOKEN = re.compile(rf"[-+]?(?:\d{{1,3}}(?:[{_SPACES}]\d{{3}})+|\d+)(?:[.,]\d+)*")


_MULT = re.compile(
    r"\s*(tsd|tausend|mio|millionen|million|mrd|milliarden|milliarde)(?![a-zäöüß])\.?",
    re.IGNORECASE,
)
_MULT_VAL = {
    "tsd": 1e3,
    "tausend": 1e3,
    "mio": 1e6,
    "million": 1e6,
    "millionen": 1e6,
    "mrd": 1e9,
    "milliarde": 1e9,
    "milliarden": 1e9,
}


def parse_number_de(s: str) -> float | None:
    """Genau eine Zahl (deutsch oder englisch formatiert); sonst None."""
    s = unicodedata.normalize("NFKC", s.replace("−", "-")) if s else s
    s = s.replace(" ", " ")
    matches = list(_NUM_TOKEN.finditer(s))
    if len(matches) != 1:
        return None
    factor = 1.0
    if mm := _MULT.match(s, matches[0].end()):
        factor = _MULT_VAL[mm[1].casefold()]
    tok = re.sub(rf"[{_SPACES}]", "", matches[0][0])
    sign = -1.0 if tok.startswith("-") else 1.0
    tok = tok.lstrip("+-")
    has_dot, has_comma = "." in tok, "," in tok
    if has_dot and has_comma:
        dec = "." if tok.rfind(".") > tok.rfind(",") else ","
        thou = "," if dec == "." else "."
        if tok.count(dec) != 1:
            return None
        tok = tok.replace(thou, "").replace(dec, ".")
    elif has_dot:
        if re.fullmatch(r"[1-9]\d{0,2}(\.\d{3})+", tok):
            tok = tok.replace(".", "")
        elif tok.count(".") > 1:
            return None
    elif has_comma:
        if tok.count(",") > 1:
            return None
        tok = tok.replace(",", ".")
    try:
        return sign * float(tok) * factor
    except ValueError:  # pragma: no cover - Regex garantiert Ziffern
        return None


_MONTHS = {
    "januar": 1,
    "jan": 1,
    "februar": 2,
    "feb": 2,
    "maerz": 3,
    "maer": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "mai": 5,
    "juni": 6,
    "jun": 6,
    "juli": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "oktober": 10,
    "okt": 10,
    "november": 11,
    "nov": 11,
    "dezember": 12,
    "dez": 12,
}
_WEEKDAY = re.compile(
    r"^(montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonnabend|sonntag"
    r"|mo|di|mi|do|fr|sa|so)\.?,?\s+"
)
_D_NUM = re.compile(r"(\d{1,2})\.\s*(\d{1,2})\.\s*(\d{4})")
_D_NUM2 = re.compile(r"(\d{1,2})\.\s*(\d{1,2})\.\s*(\d{2})")
_D_ISO = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")
_D_NAME = re.compile(r"(\d{1,2})\.?\s*([a-z]+)\.?\s*(\d{4})")


def _mk(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def parse_date_de(s: str) -> date | None:
    t = unicodedata.normalize("NFKC", s).casefold().translate(_UMLAUTS)
    t = re.sub(r"\s+", " ", t).strip().rstrip(".").strip()
    t = _WEEKDAY.sub("", t)
    if m := _D_ISO.fullmatch(t):
        return _mk(int(m[1]), int(m[2]), int(m[3]))
    if m := _D_NUM.fullmatch(t):
        return _mk(int(m[3]), int(m[2]), int(m[1]))
    if m := _D_NUM2.fullmatch(t):
        return _mk(2000 + int(m[3]), int(m[2]), int(m[1]))
    if m := _D_NAME.fullmatch(t):
        month = _MONTHS.get(m[2])
        return _mk(int(m[3]), month, int(m[1])) if month else None
    return None
