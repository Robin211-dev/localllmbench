import pytest

from llmbench.sandbox import sandbox_available
from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import Item
from llmbench.tasks.gen import code
from llmbench.tasks.registry import validate_items

_OK, _DETAIL = sandbox_available()
needs_sandbox = pytest.mark.skipif(not _OK, reason=f"Sandbox nicht verfügbar: {_DETAIL}")

SEEDS = [1, 2, 3]


def _items() -> list[Item]:
    return [it for s in SEEDS for it in code.generate(s, 40)]


def _verdict(item: Item, content: str) -> Verdict:
    return item.score(ModelOutput(content=content)).verdict


def test_determinism() -> None:
    assert code.generate(1, 12) == code.generate(1, 12)
    assert code.generate(1, 12) != code.generate(2, 12)


def test_alternating_subtypes_and_ids_unique() -> None:
    for s in SEEDS:
        items = code.generate(s, 40)
        assert [it.subtype for it in items] == ["sql", "regex"] * 20
        validate_items(items, "code")  # eindeutige IDs und Hashes


def test_prompt_contents() -> None:
    for it in _items():
        if it.subtype == "sql":
            assert "Antworte mit genau einer SQL-Abfrage in einem ```sql-Codeblock." in it.prompt
            assert "CREATE TABLE kunden" in it.prompt
            assert "INSERT INTO" not in it.prompt
            assert "Ergebnisspalten" in it.prompt
        else:
            assert "Regel (vollständig):" in it.prompt
            assert "```python-Codeblock" in it.prompt


def test_expected_rows_nonempty_and_db_size() -> None:
    for it in _items():
        if it.subtype != "sql":
            continue
        assert it.spec["expected_rows"], it.id
        for table, lo in (("kunden", 6), ("bestellungen", 10), ("artikel", 5)):
            assert it.spec["schema_sql"].count(f"INSERT INTO {table} ") >= lo


def test_regex_tests_counts() -> None:
    for it in _items():
        if it.subtype != "regex" or it.meta["mode"] != "is_valid":
            continue
        t = it.spec["tests"]
        assert 6 <= t.count("def test_treffer_") <= 10
        assert 6 <= t.count("def test_nichttreffer_") <= 10


def test_both_modes_and_all_formats_occur() -> None:
    reg = [it for it in _items() if it.subtype == "regex"]
    assert {it.meta["mode"] for it in reg} == {"is_valid", "extract_all"}
    assert {it.meta["format"] for it in reg} == set(code.FORMATS)


@needs_sandbox
@pytest.mark.parametrize("seed", SEEDS)
def test_reference_correct_and_sql_perturbation_wrong(seed: int) -> None:
    for it in code.generate(seed, 40):
        assert _verdict(it, it.reference) is Verdict.CORRECT, it.id
        if it.subtype == "sql":
            assert _verdict(it, it.meta["perturbed"]) is Verdict.WRONG, it.id


@needs_sandbox
def test_sql_without_where_is_wrong() -> None:
    it = next(i for i in code.generate(1, 40) if i.meta.get("template") == "name, seit")
    assert _verdict(it, "```sql\nSELECT name, seit FROM kunden\n```") is Verdict.WRONG


@needs_sandbox
def test_unanchored_regex_fails() -> None:
    items = [it for it in _items() if it.subtype == "regex" and it.meta["mode"] == "is_valid"]
    assert items
    for it in items:
        bad = it.reference.replace("_RE.fullmatch(", "_RE.search(")
        assert bad != it.reference
        assert _verdict(it, bad) is not Verdict.CORRECT, it.id


@needs_sandbox
def test_wrong_regex_function_is_wrong() -> None:
    it = next(i for i in code.generate(1, 40) if i.subtype == "regex")
    fn = it.spec["entrypoint"]
    const = "True" if fn == "is_valid" else "[]"
    arg = "s" if fn == "is_valid" else "text"
    out = f"```python\ndef {fn}({arg}):\n    return {const}\n```"
    assert _verdict(it, out) is Verdict.WRONG
