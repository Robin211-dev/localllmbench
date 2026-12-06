import pytest

from llmbench.sandbox import sandbox_available
from llmbench.scorers import ModelOutput, Verdict, score
from llmbench.scorers.sql_result import extract_sql, rows_match

_OK, _DETAIL = sandbox_available()
needs_sandbox = pytest.mark.skipif(not _OK, reason=f"Sandbox nicht verfügbar: {_DETAIL}")

SCHEMA = (
    "CREATE TABLE p (id INTEGER, name TEXT, price REAL, note TEXT);"
    "INSERT INTO p VALUES (1, 'a', 1.5, NULL), (2, 'b', 2.5, 'x'), (3, 'c', 0.5, NULL);"
)
SPEC = {"schema_sql": SCHEMA, "expected_rows": [[1, "a"], [2, "b"]]}


def run(sql: str, spec=None, fenced=True):
    content = f"```sql\n{sql}\n```" if fenced else sql
    return score("sql_result", ModelOutput(content), spec or SPEC)


def test_extract_sql():
    assert extract_sql("```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("```\nselect 2\n```") == "select 2"
    assert extract_sql("with x as (select 1) select * from x") is not None
    assert extract_sql("Hallo") is None


def test_rows_match_logic():
    assert rows_match([[1.0000001]], [[1]], ordered=False, tol=1e-6)
    assert not rows_match([[1.1]], [[1]], ordered=False, tol=1e-6)
    assert rows_match([[2], [1]], [[1], [2]], ordered=False, tol=1e-6)
    assert not rows_match([[2], [1]], [[1], [2]], ordered=True, tol=1e-6)
    assert rows_match([[None]], [[None]], ordered=True, tol=1e-6)
    assert not rows_match([[None]], [[0]], ordered=True, tol=1e-6)
    assert not rows_match([["A"]], [["a"]], ordered=True, tol=1e-6)
    assert not rows_match([[1], [1]], [[1], [2]], ordered=False, tol=1e-6)


def test_no_sql_format_error():
    assert run("kein sql hier", fenced=False).verdict is Verdict.FORMAT_ERROR
    assert run("DROP TABLE p").verdict is Verdict.FORMAT_ERROR


@needs_sandbox
def test_correct_and_order_free():
    s = run("SELECT id, name FROM p WHERE id < 3 ORDER BY id DESC")
    assert s.verdict is Verdict.CORRECT
    s = run("select id, name from p where id < 3 order by id DESC", {**SPEC, "order_matters": True})
    assert s.verdict is Verdict.WRONG


@needs_sandbox
def test_unfenced_with_and_floats_nulls():
    spec = {"schema_sql": SCHEMA, "expected_rows": [[2.5000000001], [None]]}
    s = run("SELECT price FROM p WHERE id=2 UNION ALL SELECT note FROM p WHERE id=1", spec)
    assert s.verdict is Verdict.CORRECT


@needs_sandbox
def test_wrong_column_order_and_values():
    assert run("SELECT name, id FROM p WHERE id < 3").verdict is Verdict.WRONG
    assert run("SELECT id, name FROM p").verdict is Verdict.WRONG


@needs_sandbox
def test_multi_statement():
    s = run("SELECT id, name FROM p WHERE id < 3; SELECT 1")
    assert s.verdict is Verdict.WRONG and "mehrere" in s.detail
    s = run("SELECT id, name FROM p WHERE id < 3;")
    assert s.verdict is Verdict.CORRECT


@needs_sandbox
def test_write_attempts_blocked():
    s = run("DROP TABLE p")
    assert s.verdict is Verdict.FORMAT_ERROR  # kein SELECT-Beginn
    s = run("WITH x AS (SELECT 1) DELETE FROM p")
    assert s.verdict is Verdict.WRONG and s.detail.startswith("sql_error")
    s = run("SELECT 1 FROM p; DROP TABLE p")
    assert s.verdict is Verdict.WRONG


@needs_sandbox
def test_sql_error():
    s = run("SELECT nope FROM p")
    assert s.verdict is Verdict.WRONG and s.detail.startswith("sql_error: ")


@needs_sandbox
def test_attach_denied():
    s = run("SELECT 1 FROM p; ATTACH DATABASE 'x.db' AS x")
    assert s.verdict is Verdict.WRONG


@needs_sandbox
def test_bad_schema_is_task_error():
    with pytest.raises(ValueError, match="schema_sql"):
        run("SELECT 1", {"schema_sql": "CREATE NOPE", "expected_rows": []})


@needs_sandbox
def test_runaway_query_timeout():
    sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c"
    s = run(sql, {"schema_sql": SCHEMA, "expected_rows": [[1]]})
    assert s.verdict is Verdict.WRONG
