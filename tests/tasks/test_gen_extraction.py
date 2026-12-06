import json
import re
from datetime import date, timedelta

import pytest

from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import Item, check_reference
from llmbench.tasks.gen import extraction

SEEDS = [1, 2, 3, 4, 5]
GERMAN_WORD = re.compile(r"\b(der|die|und)\b")


def _all_items() -> list[Item]:
    return [it for s in SEEDS for it in extraction.generate(s, 60)]


def _de_num(s: str) -> float:
    return float(s.replace(".", "").replace(",", "."))


def _score(item: Item, content: str) -> Verdict:
    return item.score(ModelOutput(content=content)).verdict


def test_determinism() -> None:
    assert extraction.generate(1, 20) == extraction.generate(1, 20)
    assert extraction.generate(1, 20) != extraction.generate(2, 20)


@pytest.mark.parametrize("seed", SEEDS)
def test_items_valid(seed: int) -> None:
    items = extraction.generate(seed, 60)
    assert len(items) == 60
    assert len({it.id for it in items}) == 60
    assert len({it.content_hash() for it in items}) == 60
    assert {it.subtype for it in items} == set(extraction.SUBTYPES)
    for i, it in enumerate(items):
        assert it.id == f"extraction/{it.subtype}/{seed}-{i}"
        assert it.area == extraction.AREA
        assert it.scorer == "json_fields"
        assert it.difficulty in {"leicht", "mittel", "schwer"}
        assert GERMAN_WORD.search(it.prompt)
        assert "Antworte ausschließlich mit einem JSON-Objekt mit den Schlüsseln" in it.prompt
        check_reference(it)


def test_data_lists_sizes() -> None:
    assert len(extraction.VORNAMEN) >= 30
    assert len(extraction.NACHNAMEN) >= 30
    assert len(extraction.FIRMEN) >= 20


def _perturbed(spec_field: dict[str, object], ref: dict[str, object], key: str) -> str:
    bad = dict(ref)
    kind = spec_field["type"]
    if kind == "number":
        bad[key] = float(ref[key]) + 1  # type: ignore[arg-type]
    elif kind == "date":
        d = date.fromisoformat(str(spec_field["value"])) + timedelta(days=1)
        bad[key] = d.strftime("%d.%m.%Y")
    else:
        bad[key] = str(ref[key]) + " Xtra"
    return json.dumps(bad, ensure_ascii=False)


def test_perturbations_never_correct() -> None:
    for it in _all_items():
        ref = json.loads(it.reference)
        for key, fs in it.spec["fields"].items():
            assert _score(it, _perturbed(fs, ref, key)) is Verdict.WRONG, (it.id, key)
            missing = {k: v for k, v in ref.items() if k != key}
            assert _score(it, json.dumps(missing)) is Verdict.WRONG, (it.id, key)


def test_format_errors() -> None:
    for it in extraction.generate(1, 8):
        assert _score(it, "Das weiß ich leider nicht.") is Verdict.FORMAT_ERROR
        assert _score(it, "") is Verdict.FORMAT_ERROR


def _amount(pattern: str, text: str) -> float:
    m = re.search(pattern, text)
    assert m, pattern
    return _de_num(m.group(1))


def test_recompute_rechnung() -> None:
    n = 0
    for it in _all_items():
        if it.subtype != "rechnung":
            continue
        t = it.prompt
        netto = _amount(r"(?:Nettobetrag beträgt|Netto) ([\d.]+,\d\d) €", t)
        rate = int(re.search(r"(\d+) %", t).group(1))  # type: ignore[union-attr]
        assert rate in (7, 19)
        brutto = round(netto * (100 + rate) / 100, 2)
        assert it.spec["fields"]["brutto"]["value"] == pytest.approx(brutto, abs=0.005)
        assert it.spec["fields"]["netto"]["value"] == pytest.approx(netto, abs=0.005)
        assert it.spec["fields"]["mwst_satz"]["value"] == rate
        nr = re.search(r"RE-\d{4}-\d{4}", t)
        assert nr and it.spec["fields"]["rechnungsnummer"]["value"] == nr.group(0)
        n += 1
    assert n >= 50


def test_recompute_bestellung() -> None:
    n = 0
    for it in _all_items():
        if it.subtype != "bestellung":
            continue
        pos = re.findall(r"(\d+) Stück [A-Za-zäöüß]+ zu je ([\d.]+,\d\d) €", it.prompt)
        assert 2 <= len(pos) <= 4
        anzahl = sum(int(q) for q, _ in pos)
        gesamt = sum(int(q) * _de_num(p) for q, p in pos)
        assert it.spec["fields"]["artikel_anzahl"]["value"] == anzahl
        assert it.spec["fields"]["gesamtpreis"]["value"] == pytest.approx(gesamt, abs=0.005)
        n += 1
    assert n >= 50


def test_recompute_arbeitsvertrag() -> None:
    n = 0
    for it in _all_items():
        if it.subtype != "arbeitsvertrag":
            continue
        t = it.prompt
        f = it.spec["fields"]
        assert f["wochenstunden"]["value"] == _amount(r"beträgt ([\d,]+) Stunden pro Woche", t)
        assert f["monatsgehalt_brutto"]["value"] == pytest.approx(
            _amount(r"Bruttomonatsgehalt von ([\d.]+,\d\d) €", t), abs=0.005
        )
        assert f["urlaubstage"]["value"] == int(
            re.search(r"beträgt (\d+) Arbeitstage", t).group(1)  # type: ignore[union-attr]
        )
        n += 1
    assert n >= 50


def test_recompute_arztbrief() -> None:
    n = 0
    for it in _all_items():
        if it.subtype != "arztbrief":
            continue
        t = it.prompt
        diag = re.search(r"Diagnose wurde (.+?) gestellt", t)
        assert diag and it.spec["fields"]["diagnose"]["value"] == diag.group(1)
        vor = re.search(r"Anamnestisch ist (.+?) bekannt", t)
        assert vor and vor.group(1) != diag.group(1)
        assert diag.group(1) in extraction.DIAGNOSEN
        assert set(extraction.THERAPIE) == set(extraction.DIAGNOSEN)
        assert f"Therapie mit {extraction.THERAPIE[diag.group(1)]}." in t
        patient = re.search(r"Patienten (\S+ \S+),", t)
        assert patient and it.spec["fields"]["patient"]["value"] == patient.group(1)
        n += 1
    assert n >= 50


def test_arztbrief_therapie_plausibel() -> None:
    exp = {
        "Migräne": "Ibuprofen 400 mg bei Bedarf",
        "Hypertonie": "Ramipril 5 mg",
        "Hypothyreose": "L-Thyroxin 75 µg",
        "Asthma bronchiale": "Salbutamol-Spray bei Bedarf",
        "Diabetes mellitus Typ 2": "Metformin 1.000 mg",
    }
    for diag, med in exp.items():
        assert extraction.THERAPIE[diag].startswith(med)
