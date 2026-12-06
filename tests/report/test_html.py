import re

from llmbench.report.html import PerfInput, QualityInput, render_report

EVIL = "<script>alert(1)</script>"


def analysis():
    cell = {
        "n": 8,
        "correct": 4,
        "wrong": 3,
        "format_error": 1,
        "task_error": 0,
        "error": 0,
        "unsupported": 0,
        "accuracy": 0.5,
        "ci_low": 0.2,
        "ci_high": 0.8,
        "mean_points": 0.5,
        "mp_low": 0.2,
        "mp_high": 0.8,
        "explorative": True,
        "format_error_share": 0.125,
    }
    uns = dict(
        cell,
        n=3,
        correct=0,
        wrong=0,
        format_error=0,
        unsupported=3,
        accuracy=None,
        ci_low=None,
        ci_high=None,
        mean_points=None,
        mp_low=None,
        mp_high=None,
        explorative=False,
        format_error_share=None,
    )
    return {
        "models": ["m1", EVIL],
        "areas": {"extraction": {"m1": cell, EVIL: cell}, "tool_calling": {"m1": cell, EVIL: uns}},
        "comparable_areas": ["extraction"],
        "common": {
            "n_items": 8,
            "per_model": {
                "m1": {
                    "accuracy": 0.5,
                    "ci_low": 0.2,
                    "ci_high": 0.8,
                    "mean_points": 0.5,
                    "mp_low": 0.2,
                    "mp_high": 0.8,
                },
                EVIL: {
                    "accuracy": None,
                    "ci_low": None,
                    "ci_high": None,
                    "mean_points": None,
                    "mp_low": None,
                    "mp_high": None,
                },
            },
        },
        "pairs": [
            {
                "a": "m1",
                "b": EVIL,
                "n": 8,
                "acc_a": 0.5,
                "acc_b": 0.4,
                "diff_points": 0.1,
                "diff_lo": -0.2,
                "diff_hi": 0.4,
                "b01": 1,
                "b10": 2,
                "p": 0.5,
                "p_holm": 0.5,
                "distinguishable": False,
            }
        ],
        "ranking": [
            {"model": "m1", "strength": 1.0, "lo": 0.5, "hi": 1.5, "group": 1},
            {"model": EVIL, "strength": 0.9, "lo": 0.4, "hi": 1.4, "group": 1},
        ],
        "notes": ["Hinweis <b>x</b>"],
    }


MANIFEST = {
    "run_id": "r1",
    "kind": "quality",
    "started_utc": "2026-12-06T17:53:46Z",
    "hardware": {"gpu": "GPU1", "cpu": "CPU1", "ram": "31 GiB"},
    "ollama": {
        "version": "0.40",
        "backend": {
            "inference_compute": [
                {"library": "Vulkan", "description": "AMD", "type": "discrete", "total": "16 GiB"}
            ]
        },
    },
    "git": {"commit": "abcdef1234567890", "dirty": True},
    "models": [
        {
            "name": "m1",
            "manifest_digest": "sha256:" + "a" * 64,
            "show": {"quantization_level": "Q4_K_M", "parameter_size": "3B"},
            "size": 2 * 2**30,
            "size_vram": 2 * 2**30,
            "offload": False,
        }
    ],
    "options": {"temperature": 0.0},
    "preset": "greedy",
    "seed": 42,
    "think": False,
    "suite": "quick",
    "suite_version": "0.1",
}


def perf(n):
    d = {"median": 100.5, "q25": 90.0, "q75": 110.0, "cv": 0.03}
    return PerfInput(
        manifest=dict(MANIFEST, kind="perf", run_id="p1"),
        summary={
            "rows": [
                {
                    "model": "m1",
                    "prompt_tokens": 128,
                    "output_tokens": 128,
                    "n": n,
                    "prefill_tps": d,
                    "decode_tps": d,
                    "ttft_ms": d,
                }
            ]
        },
    )


META = {
    "generated": "2026-12-06 18:00:00",
    "version": "0.1.0",
    "commit": "abc" * 10,
    "rescore": {"done": True, "changed": 3, "transitions": {"wrong->correct": 3}},
}


def render(n=2):
    return render_report([QualityInput(analysis(), [MANIFEST])], [perf(n)], META)


def test_sections():
    h = render()
    for t in (
        "Kopf",
        "Lauf-Steckbrief",
        "Ranking",
        "Gemeinsamer Gesamtwert",
        "Paarvergleiche",
        "Bereiche",
        "Hinweise",
        "Geschwindigkeit",
        "Methodik",
    ):
        assert f"<h2>{t}" in h
    assert "Kein Bewertungsmodell; nur maschinell geprüfte Aufgaben." in h
    assert "Gleiche Gruppe = nicht unterscheidbar" in h
    assert "wrong-&gt;correct: 3" in h and "Digest" in h and "aaaaaaaaaaaa" in h
    assert "12,5 %" in h and "nicht unterstützt" in h


def test_no_external_or_script():
    h = render()
    assert not re.search(r"<script|\bsrc=|href=[\"']?https?:|@import|url\(", h, re.I)


def test_escape():
    h = render()
    assert EVIL not in h
    assert "&lt;script&gt;" in h
    assert "<b>x</b>" not in h


def test_perf_warning_and_marks():
    assert "Funktionstest, keine belastbare Messung" in render(2)
    assert "Funktionstest" not in render(10)
    h = render()
    assert "explorativ" in h and "nicht unterscheidbar</span>" in h
    assert "100,5" in h


def test_empty_inputs():
    h = render_report([], [], {})
    assert "Kein Bewertungsmodell" in h


def test_human_section():
    meta = {"generated": "x", "version": "1", "commit": "c"}
    assert "Menschliche Bewertung" not in render_report([], [], meta)
    assert "Menschliche Bewertung" not in render_report([], [], meta, human={"n_votes": 0})
    h = {
        "n_votes": 3,
        "n_skipped": 1,
        "notes": ["Weniger als 50 Stimmen (3): explorativ"],
        "per_model": [{"model": EVIL, "wins": 2, "losses": 1, "ties": 0, "n": 3}],
        "ranking": [{"model": EVIL, "strength": 0.1, "lo": -0.5, "hi": 0.7, "group": 1}],
    }
    out = render_report([], [], meta, human=h)
    assert "Menschliche Bewertung (getrennt von maschinellen Scores)" in out
    assert EVIL not in out and "&lt;script&gt;" in out
    assert "explorativ" in out
