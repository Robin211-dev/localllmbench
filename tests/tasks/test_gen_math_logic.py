import itertools
import re
from datetime import date, timedelta

import pytest

from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import Item, check_reference
from llmbench.tasks.gen import math_logic

SEEDS = [1, 2, 3, 4, 5]
GERMAN_WORD = re.compile(r"\b(der|die|und)\b", re.IGNORECASE)


def _all_items() -> list[Item]:
    return [it for s in SEEDS for it in math_logic.generate(s, 60)]


def _de_num(s: str) -> float:
    return float(s.replace(".", "").replace(",", "."))


def _score(item: Item, content: str) -> Verdict:
    return item.score(ModelOutput(content=content)).verdict


def _sub(items: list[Item], sub: str) -> list[Item]:
    out = [it for it in items if it.subtype == sub]
    assert len(out) >= 30
    return out


def test_determinism() -> None:
    assert math_logic.generate(1, 21) == math_logic.generate(1, 21)
    assert math_logic.generate(1, 21) != math_logic.generate(2, 21)


@pytest.mark.parametrize("seed", SEEDS)
def test_items_valid(seed: int) -> None:
    items = math_logic.generate(seed, 60)
    assert len({it.id for it in items}) == 60
    assert len({it.content_hash() for it in items}) == 60
    assert {it.subtype for it in items} == set(math_logic.SUBTYPES)
    for i, it in enumerate(items):
        assert it.id == f"math_logic/{it.subtype}/{seed}-{i}"
        assert it.area == math_logic.AREA
        assert it.scorer == ("date" if it.subtype == "datum_frist" else "number")
        assert it.difficulty in {"leicht", "mittel", "schwer"}
        assert GERMAN_WORD.search(it.prompt)
        assert "Antwort: …" in it.prompt
        assert "Antwort:" in it.reference
        check_reference(it)


def test_perturbations_never_correct() -> None:
    for it in _all_items():
        if it.scorer == "number":
            t = it.spec["target"]
            for bad in (t + 1, t - 1, t * 2 + 3):
                assert _score(it, f"Antwort: {bad}") is Verdict.WRONG, it.id
        else:
            d = date.fromisoformat(it.spec["target"]) + timedelta(days=1)
            assert _score(it, f"Antwort: {d.strftime('%d.%m.%Y')}") is Verdict.WRONG, it.id


def test_format_errors() -> None:
    for it in _all_items():
        lines = [x for x in it.reference.splitlines() if not x.startswith("Antwort:")]
        assert _score(it, "\n".join(lines)) is Verdict.FORMAT_ERROR, it.id


def test_recompute_prozent() -> None:
    for it in _sub(_all_items(), "prozent"):
        t = it.prompt
        if m := re.search(r"kostet ([\d.,]+) €\. Im Schlussverkauf werden (\d+) % Rabatt", t):
            exp = _de_num(m[1]) * (100 - int(m[2])) / 100
        elif m := re.search(r"Monatsmiete von ([\d.,]+) € steigt um (\d+) %", t):
            exp = _de_num(m[1]) * (100 + int(m[2])) / 100
        elif m := re.search(r"von ([\d.]+) € auf ([\d.]+) € gestiegen", t):
            exp = (_de_num(m[2]) - _de_num(m[1])) / _de_num(m[1]) * 100
        elif m := re.search(r"netto ([\d.]+),00 €\. Die Mehrwertsteuer beträgt (\d+) %", t):
            exp = _de_num(m[1]) * (100 + int(m[2])) / 100
        elif m := re.search(r"inklusive (\d+) % Mehrwertsteuer ([\d.,]+) €", t):
            exp = _de_num(m[2]) / (100 + int(m[1])) * 100
        else:
            raise AssertionError(t)
        assert it.spec["target"] == pytest.approx(exp, abs=1e-6), it.id


def test_recompute_dreisatz() -> None:
    for it in _sub(_all_items(), "dreisatz"):
        t = it.prompt
        if m := re.search(r"(\d+) Stück .* kosten zusammen ([\d.,]+) €.* (\d+) Stück", t):
            exp = _de_num(m[2]) / int(m[1]) * int(m[3])
        elif m := re.search(r"(\d+) Arbeiter brauchen .* (\d+) Tage\..* (\d+) Arbeiter", t):
            exp = int(m[1]) * int(m[2]) / int(m[3])
        elif m := re.search(r"verbraucht (\d+) Liter .* Strecke von ([\d.]+) km", t):
            exp = int(m[1]) * _de_num(m[2]) / 100
        else:
            raise AssertionError(t)
        assert it.spec["target"] == pytest.approx(exp, abs=1e-6), it.id


def test_recompute_einheiten() -> None:
    for it in _sub(_all_items(), "einheiten"):
        t = it.prompt
        if m := re.search(r"mit ([\d,.]+) km/h", t):
            exp = _de_num(m[1]) / 3.6
        elif m := re.search(r"mit ([\d,.]+) m/s", t):
            exp = _de_num(m[1]) * 3.6
        elif m := re.search(r"fasst ([\d,.]+) Liter", t):
            exp = _de_num(m[1]) * 1000
        elif m := re.search(r"enthält ([\d,.]+) Milliliter", t):
            exp = _de_num(m[1]) / 1000
        elif m := re.search(r"dauert ([\d,.]+) Minuten", t):
            exp = _de_num(m[1]) / 60
        elif m := re.search(r"dauert ([\d,.]+) Stunden", t):
            exp = _de_num(m[1]) * 60
        else:
            raise AssertionError(t)
        assert it.spec["target"] == pytest.approx(exp, abs=1e-6), it.id


def test_recompute_zinsen() -> None:
    for it in _sub(_all_items(), "zinsen"):
        m = re.search(
            r"Kapital von ([\d.]+) € wird (?:(\d+) Jahre?|(\d+) Monate) lang .* von ([\d,]+) %",
            it.prompt,
        )
        assert m, it.prompt
        monate = int(m[3]) if m[3] else 12 * (int(m[2]) if m[2] else 1)
        k = _de_num(m[1])
        zins = k * _de_num(m[4]) / 100 * monate / 12
        exp = zins + k if "Guthaben" in it.prompt else zins
        assert it.spec["target"] == pytest.approx(exp, abs=1e-6), it.id
        assert it.spec["abs_tol"] == 0.01


def test_recompute_datum_frist() -> None:
    months = {m: i + 1 for i, m in enumerate(math_logic.MONATE)}
    for it in _sub(_all_items(), "datum_frist"):
        t = it.prompt
        if m := re.search(r"(\d{1,2})\. ([A-Za-zä]+) (\d{4})", t):
            start = date(int(m[3]), months[m[2]], int(m[1]))
        else:
            m = re.search(r"(\d\d)\.(\d\d)\.(\d{4})", t)
            assert m
            start = date(int(m[3]), int(m[2]), int(m[1]))
        n = re.search(r"(\d+) (Tagen|Wochen?)", t)
        assert n
        days = int(n[1]) * (7 if n[2].startswith("Woche") else 1)
        assert it.spec["target"] == (start + timedelta(days=days)).isoformat(), it.id


def test_recompute_tabelle() -> None:
    for it in _sub(_all_items(), "tabelle"):
        t = it.prompt
        rows = [
            [c.strip() for c in ln.strip("|").split("|")]
            for ln in t.splitlines()
            if ln.startswith("| ") and "Monat" not in ln
        ]
        col = re.search(r"Spalte „(.+)“", t)
        assert col
        idx = {"Menge": 1, "Umsatz (€)": 2}[col[1]]
        vals = [int(r[idx].replace(".", "")) for r in rows]
        exp = sum(vals) if "die Summe" in t else sum(vals) / len(vals)
        assert it.spec["target"] == pytest.approx(exp, abs=1e-9), it.id


def _solutions(names: list[str], clues: list[str]) -> list[dict[str, int]]:
    out = []
    for perm in itertools.permutations(range(1, len(names) + 1)):
        pos = dict(zip(names, perm, strict=True))
        ok = True
        for c in clues:
            if m := re.fullmatch(r"(\w+) kommt vor (\w+) ins Ziel\.", c):
                ok = pos[m[1]] < pos[m[2]]
            elif m := re.fullmatch(r"(\w+) kommt direkt nach (\w+) ins Ziel\.", c):
                ok = pos[m[1]] == pos[m[2]] + 1
            elif m := re.fullmatch(r"(\w+) kommt zwischen (\w+) und (\w+) ins Ziel\.", c):
                lo, hi = sorted((pos[m[2]], pos[m[3]]))
                ok = lo < pos[m[1]] < hi
            elif m := re.fullmatch(r"(\w+) belegt nicht Platz (\d)\.", c):
                ok = pos[m[1]] != int(m[2])
            elif m := re.fullmatch(r"(\w+) belegt Platz (\d)\.", c):
                ok = pos[m[1]] == int(m[2])
            else:
                raise AssertionError(c)
            if not ok:
                break
        if ok:
            out.append(pos)
    return out


def _reihenfolge_items() -> list[Item]:
    out = [it for it in _sub(_all_items(), "logik") if it.meta.get("variant") == "reihenfolge"]
    assert len(out) >= 10
    return out


def test_reihenfolge_unique_minimal_and_no_direct_hint() -> None:
    for it in _reihenfolge_items():
        t = it.prompt
        clues = re.findall(r"^- (.+)$", t, re.MULTILINE)
        names_m = re.search(r"starten (.+) und (\w+)\.", t)
        assert names_m
        nm = [x.strip() for x in names_m[1].split(",")] + [names_m[2]]
        assert len(nm) in (4, 5)
        sols = _solutions(nm, clues)
        assert len(sols) == 1, t
        ask = re.search(r"Platz landet (\w+)\?", t)
        assert ask and ask[1] in nm
        assert sols[0][ask[1]] == it.spec["target"], it.id
        # kein Hinweis nennt den Platz der gefragten Person direkt
        assert not any(c.startswith(f"{ask[1]} belegt Platz") for c in clues), t
        # meta passt zum Prompt
        assert len(it.meta["clues"]) == len(clues)
        assert it.meta["ask"] == ask[1]
        # minimal: ohne jeden einzelnen Hinweis nicht mehr eindeutig
        for i in range(len(clues)):
            rest = clues[:i] + clues[i + 1 :]
            assert len(_solutions(nm, rest)) > 1, (it.id, clues[i])
        # keine Widersprüche / Duplikate
        assert len(set(clues)) == len(clues)


def test_reihenfolge_has_five_persons_and_zwischen() -> None:
    items = _reihenfolge_items()
    assert any("starten" in it.prompt and it.prompt.count(",") >= 3 for it in items)
    assert any("zwischen" in it.prompt for it in items)


def test_produkte_grammatik_und_preise() -> None:
    bad = re.compile(r"\b(ein|eine|der|die|das)\s+[a-zäöü]+\s+(kostet|kosten)")
    for it in _all_items():
        assert not bad.search(it.prompt), it.prompt
    for name, lo, hi in math_logic.PRODUKTE:
        assert name[0].isupper()
        assert name.split()[0] in {"Ein", "Eine"}
        assert all(w[0].isupper() for w in name.split()[1:]), name
        assert lo < hi
    spans = {n: (lo, hi) for n, lo, hi in math_logic.PRODUKTE}
    seen = set()
    for s in range(1, 30):
        for it in math_logic.generate(s, 14):
            m = re.search(r"\n\n(.+?) kostet ([\d.]+),\d\d €\.", it.prompt)
            if m and m[1] in spans:
                price = int(m[2].replace(".", ""))
                lo, hi = spans[m[1]]
                assert lo <= price <= hi, it.prompt
                seen.add(m[1])
    assert len(seen) >= 6
    for s in range(1, 30):
        for it in math_logic.generate(s, 14):
            m = re.search(r"Monatsmiete von ([\d.]+),\d\d €", it.prompt)
            if m:
                assert 400 <= int(m[1].replace(".", "")) <= 1800, it.prompt


def test_recompute_logik() -> None:
    seen = set()
    for it in _sub(_all_items(), "logik"):
        t = it.prompt
        if m := re.search(
            r"(\w+) ist heute (\d) Mal so alt wie (\w+)\. In (\d+) Jahren .* (\d+) Jahre", t
        ):
            k, jahre, summe = int(m[2]), int(m[4]), int(m[5])
            jung = (summe - 2 * jahre) / (k + 1)
            assert jung == int(jung)
            ask = re.search(r"Wie alt ist (\w+) heute", t)
            assert ask
            exp = jung * k if ask[1] == m[1] else jung
            seen.add("alter")
        elif m := re.search(
            r"multipliziere sie mit (\d+) und (addiere|subtrahiere) danach (\d+)\. .* ist (\d+)\.",
            t,
        ):
            sign = 1 if m[2] == "addiere" else -1
            exp = (int(m[4]) - sign * int(m[3])) / int(m[1])
            assert exp == int(exp)
            seen.add("zahl")
        else:
            clues = re.findall(r"^- (.+)$", t, re.MULTILINE)
            names = re.search(r"starten (.+) und (\w+)\.", t)
            assert names
            nm = [x.strip() for x in names[1].split(",")] + [names[2]]
            sols = _solutions(nm, clues)
            assert len(sols) == 1, t
            ask = re.search(r"Platz landet (\w+)\?", t)
            assert ask
            exp = sols[0][ask[1]]
            seen.add("reihenfolge")
        assert it.spec["target"] == exp, it.id
    assert seen == {"alter", "zahl", "reihenfolge"}
