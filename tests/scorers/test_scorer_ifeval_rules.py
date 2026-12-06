import pytest

from llmbench.scorers import ModelOutput, Verdict, score
from llmbench.scorers.ifeval_rules import count_words


def run(text, *rules):
    return score("ifeval_rules", ModelOutput(text), {"rules": list(rules)})


def test_count_words():
    assert count_words("Das ist ein Test.") == 4
    assert count_words("Rot-Weiß-Rot ist schön") == 3
    assert count_words("Über 3 Äpfel") == 3
    assert count_words("") == 0


@pytest.mark.parametrize(
    ("rule", "good", "bad"),
    [
        ({"type": "max_words", "n": 3}, "eins zwei drei", "eins zwei drei vier"),
        ({"type": "min_words", "n": 3}, "eins zwei drei", "eins zwei"),
        ({"type": "max_words", "n": 1}, "Rot-Weiß", "Rot Weiß"),
        ({"type": "exact_bullets", "n": 2}, "- a\n* b\nText", "- a\n- b\n• c"),
        ({"type": "exact_bullets", "n": 1}, "• eins", "**fett** ohne Liste"),
        ({"type": "must_include", "words": ["Haus", "Baum"]}, "BAUM und haus", "Hausbau, Baum"),
        ({"type": "must_exclude", "words": ["nicht"]}, "Hausbau", "Das ist NICHT gut"),
        ({"type": "starts_with", "text": "Liebe"}, "  Liebe Grüße", "Hallo Liebe"),
        ({"type": "ends_with", "text": "Ende."}, "Alles Ende.\n", "Ende. Nicht"),
        ({"type": "no_char", "char": "e"}, "Hallo Wolt", "Hallo Erde"),
        ({"type": "paragraphs", "n": 2}, "a\n\nb", "a\nb"),
        ({"type": "paragraphs", "n": 2}, "a\n \n\n\nb", "a\n\nb\n\nc"),
        ({"type": "max_sentences", "n": 2}, "Eins. Zwei!", "Eins. Zwei! Drei?"),
        ({"type": "json_only"}, '{"a": 1}', 'Hier: {"a": 1}'),
        ({"type": "json_only"}, "[1, 2]", "{kaputt"),
    ],
)
def test_each_rule(rule, good, bad):
    g = run(good, rule)
    assert g.verdict is Verdict.CORRECT and g.points == 1
    b = run(bad, rule)
    assert b.verdict is Verdict.WRONG and b.points == 0
    assert rule["type"] in b.detail


def test_partial_points_and_detail():
    r = run(
        "Hallo Welt",
        {"type": "max_words", "n": 5},
        {"type": "must_include", "words": ["Katze"]},
        {"type": "no_char", "char": "x"},
        {"type": "starts_with", "text": "Tschüss"},
    )
    assert r.verdict is Verdict.WRONG and r.points == pytest.approx(0.5)
    assert "must_include" in r.detail and "starts_with" in r.detail
    assert "max_words" not in r.detail


def test_all_rules_pass():
    text = "Liebe Welt\n\nSchön, dass du da bist."
    r = run(
        text,
        {"type": "starts_with", "text": "Liebe"},
        {"type": "ends_with", "text": "bist."},
        {"type": "paragraphs", "n": 2},
        {"type": "must_include", "words": ["schön"]},
        {"type": "max_sentences", "n": 2},
    )
    assert r.verdict is Verdict.CORRECT


@pytest.mark.parametrize("text", ["", "   \n", "<think>nur Denken</think>"])
def test_empty_is_format_error(text):
    r = run(text, {"type": "max_words", "n": 5})
    assert r.verdict is Verdict.FORMAT_ERROR and r.points == 0


def test_think_block_not_counted():
    r = run("<think>eins zwei drei vier fünf sechs</think>kurz", {"type": "max_words", "n": 2})
    assert r.verdict is Verdict.CORRECT


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"rules": []},
        {"rules": [{"type": "unbekannt"}]},
        {"rules": [{"type": "max_words"}]},
        {"rules": [{"type": "max_words", "n": -1}]},
        {"rules": [{"type": "no_char", "char": "ab"}]},
        {"rules": [{"type": "must_include", "words": []}]},
        {"rules": [{"type": "json_only", "n": 1}]},
        {"rules": [{"type": "paragraphs", "n": 0}]},
    ],
)
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        score("ifeval_rules", ModelOutput("x"), spec)
