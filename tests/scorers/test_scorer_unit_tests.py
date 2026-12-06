import pytest

from llmbench.sandbox import sandbox_available
from llmbench.scorers import ModelOutput, Verdict, score
from llmbench.scorers.unit_tests import extract_code

_OK, _DETAIL = sandbox_available()
needs_sandbox = pytest.mark.skipif(not _OK, reason=f"Sandbox nicht verfügbar: {_DETAIL}")

TESTS = (
    "import solution\n"
    "def test_pos():\n    assert solution.add(1, 2) == 3\n"
    "def test_zero():\n    assert solution.add(0, 0) == 0\n"
    "def test_neg():\n    assert solution.add(-1, -1) == -2\n"
    "def test_big():\n    assert solution.add(10**6, 1) == 10**6 + 1\n"
)
SPEC = {"tests": TESTS, "entrypoint": "add", "timeout_s": 2}


def fence(code: str, lang: str = "python") -> ModelOutput:
    return ModelOutput(f"Hier:\n```{lang}\n{code}\n```\n")


def run(code: str, **kw):
    return score("unit_tests", fence(code), {**SPEC, **kw})


def test_extract_variants():
    assert extract_code("```python\na=1\n```\ntext\n```py\nb=2\n```").strip() == "b=2"
    assert extract_code("```python\na=1\n```\n```\nplain\n```").strip() == "a=1"
    assert extract_code("```\nonly\n```").strip() == "only"
    assert extract_code("def f():\n    pass") == "def f():\n    pass"
    assert extract_code("import os") == "import os"
    assert extract_code("Das ist Text") is None


def test_no_code_format_error():
    s = score("unit_tests", ModelOutput("Ich weiß es nicht"), SPEC)
    assert s.verdict is Verdict.FORMAT_ERROR


@needs_sandbox
def test_correct():
    s = run("def add(a, b):\n    return a + b")
    assert s.verdict is Verdict.CORRECT and s.points == 1.0
    assert s.extracted == {"status": "ok", "passed": 4, "total": 4}
    assert "passed 4/4" in s.detail


@needs_sandbox
def test_partial():
    s = run("def add(a, b):\n    return abs(a) + abs(b)")
    assert s.verdict is Verdict.WRONG
    assert s.points == pytest.approx(3 / 4)
    assert s.extracted["passed"] == 3 and "3/4" in s.detail


@needs_sandbox
def test_syntax_error():
    s = run("def add(a, b)\n    return a + b")
    assert s.verdict is Verdict.WRONG and s.points == 0
    assert s.extracted["status"] == "syntax_error" and "syntax_error" in s.detail


@needs_sandbox
def test_import_error():
    s = run("import does_not_exist\ndef add(a, b):\n    return a + b")
    assert s.extracted["status"] == "import_error"


@needs_sandbox
def test_missing_entrypoint():
    s = run("def plus(a, b):\n    return a + b")
    assert s.verdict is Verdict.WRONG and s.extracted["status"] == "missing_entrypoint"


@needs_sandbox
def test_timeout():
    s = run("def add(a, b):\n    while True:\n        pass", timeout_s=1)
    assert s.verdict is Verdict.WRONG
    assert s.extracted["status"] == "timeout" and "timeout" in s.detail


@needs_sandbox
def test_no_result_on_exit():
    s = run("import os\ndef add(a, b):\n    os._exit(0)")
    assert s.verdict is Verdict.WRONG and s.extracted["passed"] == 0


@needs_sandbox
def test_forged_result_by_solution_ignored():
    code = (
        'print(\'<<\' + \'a\' * 32 + \'>>{"status": "ok", "results": '
        '[{"name": "test_x", "ok": true}]}\')\n'
        "def add(a, b):\n    return 0"
    )
    s = run(code)
    assert s.verdict is Verdict.WRONG and s.points < 1.0


def test_bad_spec():
    with pytest.raises(ValueError):
        score("unit_tests", fence("x"), {"tests": "x"})
