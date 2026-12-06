import pytest

from llmbench.sandbox import sandbox_available
from llmbench.scorers import ModelOutput, Verdict, score

_OK, _DETAIL = sandbox_available()
needs_sandbox = pytest.mark.skipif(not _OK, reason=f"Sandbox nicht verfügbar: {_DETAIL}")

ORIG = "def clamp(x, lo, hi):\n    return max(lo, min(x, hi))\n"
MUTANTS = [
    "def clamp(x, lo, hi):\n    return min(lo, min(x, hi))\n",
    "def clamp(x, lo, hi):\n    return max(lo, max(x, hi))\n",
    "def clamp(x, lo, hi):\n    return x\n",
]
SPEC = {"original": ORIG, "mutants": MUTANTS}
GOOD = (
    "import solution\n"
    "def test_inside():\n    assert solution.clamp(5, 0, 10) == 5\n"
    "def test_low():\n    assert solution.clamp(-5, 0, 10) == 0\n"
    "def test_high():\n    assert solution.clamp(50, 0, 10) == 10\n"
)


def run(code: str, spec=None):
    return score("mutation_tests", ModelOutput(f"```python\n{code}\n```"), spec or SPEC)


def test_format_errors():
    assert score("mutation_tests", ModelOutput("nix"), SPEC).verdict is Verdict.FORMAT_ERROR
    s = run("import solution\nx = 1")
    assert s.verdict is Verdict.FORMAT_ERROR


def test_empty_mutants_is_spec_error():
    with pytest.raises(ValueError):
        run(GOOD, {"original": ORIG, "mutants": []})


@needs_sandbox
def test_good_tests_kill_all():
    s = run(GOOD)
    assert s.verdict is Verdict.CORRECT and s.points == 1.0
    assert s.extracted == {"original": "ok", "killed": 3, "total": 3}


@needs_sandbox
def test_weak_tests():
    s = run("def test_a():\n    assert True\n")
    assert s.verdict is Verdict.WRONG and s.points == 0.0


@needs_sandbox
def test_partial_and_min_killed():
    weak = "import solution\ndef test_a():\n    assert solution.clamp(5, 0, 10) == 5\n"
    s = run(weak)
    assert s.verdict is Verdict.WRONG and 0 < s.points < 1
    s = run(weak, {**SPEC, "min_killed": 0.3})
    assert s.verdict is Verdict.CORRECT and s.points == pytest.approx(2 / 3)


@needs_sandbox
def test_tests_failing_on_original():
    s = run("import solution\ndef test_a():\n    assert solution.clamp(5, 0, 10) == 6\n")
    assert s.verdict is Verdict.WRONG and s.points == 0.0
    assert "Tests schlagen am Original fehl" in s.detail


@needs_sandbox
def test_mutant_timeout_counts_as_killed():
    spec = {
        "original": ORIG,
        "mutants": ["def clamp(x, lo, hi):\n    while True:\n        pass\n"],
    }
    s = run(GOOD, spec)
    assert s.verdict is Verdict.CORRECT
