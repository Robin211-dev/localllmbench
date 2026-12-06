import json
import re

import pytest

from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import Item, check_reference
from llmbench.tasks.gen import structured

SEEDS = [1, 2, 3, 4, 5]
GERMAN_WORD = re.compile(r"\b(der|die|und)\b", re.IGNORECASE)


def _all_items() -> list[Item]:
    return [it for s in SEEDS for it in structured.generate(s, 60)]


def _sub(sub: str) -> list[Item]:
    out = [it for it in _all_items() if it.subtype == sub]
    assert len(out) >= 60
    return out


def _score(item: Item, content: str) -> Verdict:
    return item.score(ModelOutput(content=content)).verdict


def _de_num(s: str) -> float:
    return float(s.replace(".", "").replace(",", "."))


def test_determinism() -> None:
    assert structured.generate(1, 20) == structured.generate(1, 20)
    assert structured.generate(1, 20) != structured.generate(2, 20)


@pytest.mark.parametrize("seed", SEEDS)
def test_items_valid(seed: int) -> None:
    items = structured.generate(seed, 60)
    assert len({it.id for it in items}) == 60
    assert len({it.content_hash() for it in items}) == 60
    assert {it.subtype for it in items} == set(structured.SUBTYPES)
    scorers = {
        "json_schema": "json_fields",
        "csv": "regex",
        "markdown_tabelle": "regex",
        "json_liste": "json_list",
    }
    for i, it in enumerate(items):
        assert it.id == f"structured/{it.subtype}/{seed}-{i}"
        assert it.area == structured.AREA
        assert it.scorer == scorers[it.subtype]
        assert it.difficulty in {"leicht", "mittel", "schwer"}
        assert GERMAN_WORD.search(it.prompt)
        assert "Antworte ausschließlich mit" in it.prompt
        check_reference(it)


def test_json_schema_has_bool_and_number() -> None:
    for it in _sub("json_schema"):
        types = [f["type"] for f in it.spec["fields"].values()]
        assert 4 <= len(types) <= 6
        assert "bool" in types
        assert "number" in types
        assert "Antworte ausschließlich mit einem JSON-Objekt mit den Schlüsseln" in it.prompt


def test_perturbations_json_schema() -> None:
    for it in _sub("json_schema"):
        ref = json.loads(it.reference)
        for key, fs in it.spec["fields"].items():
            bad = dict(ref)
            if fs["type"] == "bool":
                bad[key] = not ref[key]
            elif fs["type"] == "number":
                bad[key] = ref[key] + 1
            elif fs["type"] == "date":
                bad[key] = "1999-01-01"
            else:
                bad[key] = ref[key] + " Xtra"
            assert _score(it, json.dumps(bad, ensure_ascii=False)) is Verdict.WRONG, (it.id, key)
            missing = {k: v for k, v in ref.items() if k != key}
            assert _score(it, json.dumps(missing)) is Verdict.WRONG, (it.id, key)


def test_perturbations_tables() -> None:
    for it in _sub("csv") + _sub("markdown_tabelle"):
        lines = it.reference.split("\n")
        assert _score(it, "\n".join(lines[:-1])) is Verdict.WRONG, it.id  # Zeile fehlt
        assert _score(it, it.reference + "\nx;1;y") is Verdict.WRONG, it.id  # Zeile zuviel
        assert _score(it, it.reference + "\n\nHoffentlich hilft das.") is Verdict.WRONG, it.id
        first = 2 if it.subtype == "markdown_tabelle" else 1
        swapped = lines[:]
        swapped[first], swapped[-1] = swapped[-1], swapped[first]
        assert _score(it, "\n".join(swapped)) is Verdict.WRONG, it.id  # Reihenfolge
        if it.subtype == "csv":
            assert _score(it, it.reference.replace(";", ",")) is Verdict.WRONG, it.id
            assert _score(it, it.reference.replace("\n", " ")) is Verdict.WRONG, it.id
        else:
            no_sep = [ln for i, ln in enumerate(lines) if i != 1]
            assert _score(it, "\n".join(no_sep)) is Verdict.WRONG, it.id


def test_tables_tolerate_code_fence() -> None:
    for it in _sub("csv")[:10] + _sub("markdown_tabelle")[:10]:
        assert _score(it, f"```\n{it.reference}\n```") is Verdict.CORRECT, it.id
        lang = "csv" if it.subtype == "csv" else "markdown"
        assert _score(it, f"```{lang}\n{it.reference}\n```\n") is Verdict.CORRECT, it.id


def test_tables_anchored() -> None:
    for it in _sub("csv")[:20] + _sub("markdown_tabelle")[:20]:
        assert _score(it, it.reference) is Verdict.CORRECT, it.id
        assert _score(it, "Hier ist die Tabelle:\n" + it.reference) is not Verdict.CORRECT
        assert _score(it, it.reference + "\nViel Erfolg!") is not Verdict.CORRECT
        assert _score(it, f"Bitte:\n```\n{it.reference}\n```") is not Verdict.CORRECT
        assert _score(it, f"```\n{it.reference}\n```\nFertig") is not Verdict.CORRECT


def test_perturbations_json_liste() -> None:
    for it in _sub("json_liste"):
        recs = json.loads(it.reference)
        assert _score(it, json.dumps(recs[:-1], ensure_ascii=False)) is Verdict.WRONG, it.id
        assert _score(it, it.reference.replace(recs[0]["name"], "Unbekannt")) is Verdict.WRONG
        assert _score(it, "```json\n" + it.reference + "\n```") is Verdict.CORRECT
        assert _score(it, "Hier: " + it.reference) is Verdict.CORRECT
        wrong_age = [dict(recs[0], alter=recs[0]["alter"] + 1), *recs[1:]]
        assert _score(it, json.dumps(wrong_age)) is Verdict.WRONG
        assert _score(it, json.dumps(recs[::-1])) is Verdict.WRONG  # Reihenfolge der Nennung
        assert _score(it, json.dumps(recs[0], ensure_ascii=False)) is Verdict.FORMAT_ERROR


def test_format_errors() -> None:
    for it in _sub("json_schema")[:20]:
        assert _score(it, "Das kann ich nicht sagen.") is Verdict.FORMAT_ERROR
        assert _score(it, "") is Verdict.FORMAT_ERROR
    for it in _sub("json_liste")[:20]:
        assert _score(it, "") is Verdict.FORMAT_ERROR
        assert _score(it, "Das kann ich nicht sagen.") is Verdict.FORMAT_ERROR
    for it in _sub("csv")[:20] + _sub("markdown_tabelle")[:20]:
        # regex-Scorer kennt kein format_error auf content: Fehlformat = wrong
        assert _score(it, "Das kann ich nicht sagen.") is Verdict.WRONG


def test_recompute_json_schema() -> None:
    seen = set()
    for it in _sub("json_schema"):
        t = it.prompt.split("Schema:")[0]
        f = {k: v["value"] for k, v in it.spec["fields"].items()}
        seen.add(it.meta["domain"])
        if it.meta["domain"] == "veranstaltung":
            m = re.search(r"etwa ([\d.]+) Gäste, das Programm dauert ([\d,]+) Stunden", t)
            assert m
            assert f["gaeste"] == _de_num(m[1])
            assert f["dauer_stunden"] == _de_num(m[2])
            assert f["eintritt_frei"] == ("Der Eintritt ist frei." in t)
            assert f["ort"] in t and f["name"] in t
        elif it.meta["domain"] == "produkt":
            m = re.search(r"kostet ([\d.]+,\d\d) € und wiegt ([\d,]+) kg", t)
            assert m
            assert f["preis_eur"] == pytest.approx(_de_num(m[1]), abs=1e-9)
            assert f["gewicht_kg"] == _de_num(m[2])
            assert f["auf_lager"] == ("nicht auf Lager" not in t)
            g = re.search(r"gibt (\d+) Jahre", t)
            assert g and f["garantie_jahre"] == int(g[1])
        else:
            m = re.search(r"mit (\d+) Wochenstunden", t)
            assert m and f["wochenstunden"] == int(m[1])
            assert f["vollzeit"] == ("Vollzeitstelle" in t)
            assert f["vollzeit"] == (int(m[1]) == 40)
    assert seen == {"veranstaltung", "produkt", "mitarbeiter"}


def _parse_rows(text: str, pattern: str) -> list[list[str]]:
    return [list(m) for m in re.findall(pattern, text)]


def test_recompute_csv() -> None:
    hits = {"personen": 0, "artikel": 0}
    for it in _sub("csv"):
        text = it.prompt.split("Text:\n")[1]
        lines = it.reference.split("\n")
        header, data = lines[0], lines[1:]
        assert len(data) == it.meta["rows"]
        assert f"„{header}“" in it.prompt
        if header == "Name;Alter;Stadt":
            rows = _parse_rows(text, r"(\w+ \w+) ist (\d+) Jahre alt und wohnt in (\w+)\.")
            exp = [";".join(r) for r in sorted(rows, key=lambda r: int(r[1]))]
            assert "aufsteigend" in it.prompt
            hits["personen"] += 1
        else:
            assert header == "Artikel;Menge;Preis"
            rows = _parse_rows(text, r"liegen (\d+) Stück (\w+) zu je ([\d.,]+) €\.")
            rows = [[a, q, p] for q, a, p in rows]
            exp = [";".join(r) for r in sorted(rows, key=lambda r: -int(r[1]))]
            assert "absteigend" in it.prompt
            hits["artikel"] += 1
        assert len(rows) == len(data)
        assert data == exp, it.id
    assert all(v > 5 for v in hits.values())


def test_recompute_markdown() -> None:
    hits = {"mitarbeiter": 0, "produkte": 0}
    for it in _sub("markdown_tabelle"):
        text = it.prompt.split("Text:\n")[1]
        lines = it.reference.split("\n")
        data = lines[2:]
        assert re.fullmatch(r"\|(---\|)+", lines[1])
        assert f"{it.meta['rows']} Datenzeilen" in it.prompt
        if lines[0] == "| Name | Abteilung | Eintritt |":
            rows = _parse_rows(
                text, r"(\w+ \w+) arbeitet in der Abteilung (\w+) und ist seit (\d+) im"
            )
            exp = [f"| {a} | {b} | {c} |" for a, b, c in sorted(rows, key=lambda r: int(r[2]))]
            hits["mitarbeiter"] += 1
        else:
            assert lines[0] == "| Produkt | Preis | Bestand |"
            rows = _parse_rows(
                text, r"Produkt (\w+) kostet ([\d.,]+) € und hat einen Bestand von (\d+) Stück"
            )
            exp = [f"| {a} | {b} | {c} |" for a, b, c in sorted(rows, key=lambda r: -_de_num(r[1]))]
            hits["produkte"] += 1
        assert len(rows) == len(data)
        assert data == exp, it.id
    assert all(v > 5 for v in hits.values())


def test_recompute_json_liste() -> None:
    for it in _sub("json_liste"):
        text = it.prompt.split("Text:\n")[1]
        found = re.findall(r"(\w+ \w+) ist (\d+) Jahre alt und lebt in (\w+)\.", text)
        recs = json.loads(it.reference)
        assert [(r["name"], str(r["alter"]), r["stadt"]) for r in recs] == found
        exp = [
            (e["name"]["value"], str(e["alter"]["value"]), e["stadt"]["value"])
            for e in it.spec["items"]
        ]
        assert exp == found
        assert {e["alter"]["type"] for e in it.spec["items"]} == {"number"}
