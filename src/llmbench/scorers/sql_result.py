"""Scorer `sql_result`: SQL läuft in der Sandbox gegen In-Memory-SQLite."""

from __future__ import annotations

import math
import re
from typing import Any

from ..sandbox import python_cmd, run_in_sandbox
from ..sandbox.harness import new_nonce, parse_marked
from .base import (
    ModelOutput,
    Score,
    SpecModel,
    clean_content,
    correct,
    format_error,
    load_spec,
    register,
    wrong,
)

_FENCE = re.compile(r"```[ \t]*([\w+-]*)[^\n]*\n(.*?)```", re.DOTALL)
_SQL_START = re.compile(r"\s*(select|with)\b", re.IGNORECASE)
_MAX_ROWS = 10000

_SQL_SCRIPT = r"""
import json, sqlite3, sys

nonce = sys.stdin.readline().strip()
sys.stdin.close()
out = sys.stdout


def emit(obj):
    out.write("\n<<" + nonce + ">>" + json.dumps(obj) + "\n")
    out.flush()


def cell(v):
    if v is None or isinstance(v, (int, float, str)):
        return v
    if isinstance(v, bytes):
        return "bytes:" + v.hex()
    return str(v)


schema = open("/work/schema.sql", encoding="utf-8").read()
query = open("/work/query.sql", encoding="utf-8").read()
conn = sqlite3.connect(":memory:")
try:
    conn.executescript(schema)
    conn.commit()
except Exception as exc:
    emit({"status": "schema_error", "message": str(exc)[:200]})
    sys.exit(0)
conn.execute("PRAGMA query_only=ON")
ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
           sqlite3.SQLITE_RECURSIVE}
conn.set_authorizer(
    lambda action, *a: sqlite3.SQLITE_OK if action in ALLOWED else sqlite3.SQLITE_DENY
)
try:
    cur = conn.execute(query)
    rows = cur.fetchmany(10001)
except sqlite3.ProgrammingError as exc:
    if "one statement" in str(exc):
        emit({"status": "multi_statement", "message": str(exc)[:200]})
    else:
        emit({"status": "sql_error", "message": str(exc)[:200]})
    sys.exit(0)
except Exception as exc:
    emit({"status": "sql_error", "message": str(exc)[:200]})
    sys.exit(0)
emit({"status": "ok", "rows": [[cell(c) for c in r] for r in rows]})
"""


class SqlResultSpec(SpecModel):
    schema_sql: str
    expected_rows: list[list[Any]]
    order_matters: bool = False
    float_tol: float = 1e-6


def extract_sql(text: str) -> str | None:
    fences: list[tuple[str, str]] = [
        (str(lang).lower(), str(body)) for lang, body in _FENCE.findall(text) if str(body).strip()
    ]
    sql = [body for lang, body in fences if lang == "sql"]
    if sql:
        return sql[-1].strip()
    if fences:
        return fences[-1][1].strip()
    if _SQL_START.match(text):
        return text.strip()
    return None


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _cell_eq(a: Any, b: Any, tol: float) -> bool:
    if _is_num(a) and _is_num(b):
        return bool(math.isclose(a, b, rel_tol=tol, abs_tol=tol))
    return bool(a == b)


def _row_eq(a: list[Any], b: list[Any], tol: float) -> bool:
    return len(a) == len(b) and all(_cell_eq(x, y, tol) for x, y in zip(a, b, strict=True))


def rows_match(
    actual: list[list[Any]], expected: list[list[Any]], *, ordered: bool, tol: float
) -> bool:
    if len(actual) != len(expected):
        return False
    if ordered:
        return all(_row_eq(a, e, tol) for a, e in zip(actual, expected, strict=True))
    rest = list(expected)
    for a in actual:
        for i, e in enumerate(rest):
            if _row_eq(a, e, tol):
                del rest[i]
                break
        else:
            return False
    return True


@register("sql_result")
def score_sql_result(output: ModelOutput, spec: dict[str, Any]) -> Score:
    sp = load_spec(SqlResultSpec, spec)
    query = extract_sql(clean_content(output))
    if query is None or not _SQL_START.match(query):
        return format_error("kein SQL (SELECT/WITH) gefunden")
    nonce = new_nonce()
    res = run_in_sandbox(
        {"schema.sql": sp.schema_sql, "query.sql": query, "run_sql.py": _SQL_SCRIPT},
        [*python_cmd(), "run_sql.py"],
        timeout_s=10,
        mem_mb=512,
        stdin_data=nonce + "\n",
    )
    if res.timed_out:
        return wrong("timeout", {"status": "timeout"})
    data = parse_marked(res.stdout, nonce)
    if data is None:
        return wrong(f"no_result (rc={res.returncode})", {"status": "no_result"})
    status = str(data.get("status"))
    if status == "multi_statement":
        return wrong("mehrere Statements nicht erlaubt", {"status": status})
    if status == "schema_error":
        raise ValueError(f"schema_sql fehlerhaft: {data.get('message')}")
    if status == "sql_error":
        return wrong(f"sql_error: {data.get('message')}", {"status": status})
    rows = data.get("rows")
    if status != "ok" or not isinstance(rows, list):
        return wrong(f"no_result ({status})", {"status": "no_result"})
    if rows_match(rows, sp.expected_rows, ordered=sp.order_matters, tol=sp.float_tol):
        return correct(f"{len(rows)} Zeilen stimmen", {"status": "ok", "rows": rows})
    return wrong(
        f"Ergebnis weicht ab ({len(rows)} Zeilen, erwartet {len(sp.expected_rows)})",
        {"status": "ok", "rows": rows},
    )
