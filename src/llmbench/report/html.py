"""Statischer HTML-Bericht (Inline-CSS, Inline-SVG, keine externen Ressourcen)."""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from typing import Any

from llmbench.report.svg import grouped_bars, hbar_ci, percent

MIN_PERF_N = 5

CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1a1a1a;--mut:#555;--line:#ccc;
--warn:#fff3cd;--wfg:#664d03}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e6e6e6;--mut:#aaa;--line:#444;
--warn:#4a3b0a;--wfg:#ffe69c}}
body{background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;max-width:1100px;
margin:1.5rem auto;padding:0 1rem;line-height:1.45}
table{border-collapse:collapse;margin:.6rem 0;font-size:.9rem}
th,td{border:1px solid var(--line);padding:.25rem .55rem;text-align:left}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.warn{background:var(--warn);color:var(--wfg);padding:.4rem .7rem;border-radius:4px}
.mut{color:var(--mut)}.mark{font-weight:600}
code{font-size:.85em}
"""


@dataclass
class QualityInput:
    """Ergebnis von analysis.stats.analyze plus die Manifeste der beteiligten Läufe."""

    analysis: dict[str, Any]
    manifests: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PerfInput:
    manifest: dict[str, Any]
    summary: dict[str, Any]


def e(v: object) -> str:
    return escape(str(v), quote=True)


def num(v: float | None, digits: int = 1) -> str:
    if v is None:
        return "–"
    return f"{v:.{digits}f}".replace(".", ",")


def pct(v: float | None) -> str:
    return "–" if v is None else percent(v)


def ci(lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return "–"
    return f"[{percent(lo)}; {percent(hi)}]"


def _table(head: list[str], rows: list[list[str]], numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    h = "".join(
        f'<th class="num">{e(c)}</th>' if i in numeric else f"<th>{e(c)}</th>"
        for i, c in enumerate(head)
    )
    body = []
    for r in rows:
        # Zellen sind bereits HTML (vom Aufrufer escaped)
        tds = "".join(
            f'<td class="num">{c}</td>' if i in numeric else f"<td>{c}</td>"
            for i, c in enumerate(r)
        )
        body.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{h}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _kv(rows: list[tuple[str, str]]) -> str:
    return _table(["Eigenschaft", "Wert"], [[e(k), v] for k, v in rows])


def _backend(m: dict[str, Any]) -> str:
    ollama = m.get("ollama") or {}
    backend = ollama.get("backend") or {}
    devs = backend.get("inference_compute") or []
    parts = []
    for d in devs:
        parts.append(
            f"{d.get('library', '?')}: {d.get('description', d.get('name', '?'))}"
            f" ({d.get('type', '?')}, {d.get('total', '?')})"
        )
    fa = backend.get("flash_attention_line")
    if fa:
        parts.append(str(fa).strip())
    return "; ".join(parts) if parts else "–"


def _offload(mod: dict[str, Any]) -> str:
    off = mod.get("offload")
    if off is None:
        return "–"
    size, vram = mod.get("size"), mod.get("size_vram")
    extra = ""
    if size and vram is not None:
        extra = f" ({num(vram / 2**30, 2)} von {num(size / 2**30, 2)} GiB im VRAM)"
    return ("ja" if off else "nein") + extra


def _digest(d: object) -> str:
    s = str(d or "")
    s = s.removeprefix("sha256:")
    return s[:12] if s else "–"


def _fmt_options(o: object) -> str:
    if not isinstance(o, dict):
        return "–"
    return ", ".join(f"{k}={v}" for k, v in o.items())


def _steckbrief(m: dict[str, Any]) -> str:
    hw = m.get("hardware") or {}
    git = m.get("git") or {}
    ollama = m.get("ollama") or {}
    title = f"Lauf {m.get('run_id', '?')} ({m.get('kind', '?')})"
    rows: list[tuple[str, str]] = [
        ("Gestartet (UTC)", e(m.get("started_utc", "–"))),
        ("GPU", e(hw.get("gpu", "–"))),
        ("CPU", e(hw.get("cpu", "–"))),
        ("RAM", e(hw.get("ram", "–"))),
        ("Ollama", e(f"{ollama.get('version', '–')}; {_backend(m)}")),
        (
            "Git-Commit",
            e(str(git.get("commit", "–"))[:12]) + (" (dirty)" if git.get("dirty") else ""),
        ),
        ("Suite", e(f"{m.get('suite', '–')} {m.get('suite_version', '')}".strip())),
        ("Preset", e(m.get("preset", "–"))),
        ("Optionen", e(_fmt_options(m.get("options")))),
        ("Seed", e(m.get("seed", "–"))),
        ("Think", e(m.get("think", "–"))),
    ]
    models = []
    for mod in m.get("models") or []:
        show = mod.get("show") or {}
        models.append(
            [
                e(mod.get("name", "?")),
                e(show.get("parameter_size", "–")),
                e(show.get("quantization_level", "–")),
                f"<code>{e(_digest(mod.get('manifest_digest')))}</code>",
                e(_offload(mod)),
            ]
        )
    mt = _table(["Modell", "Größe", "Quantisierung", "Digest", "VRAM-Offload"], models)
    return f"<h3>{e(title)}</h3>{_kv(rows)}{mt}"


def _ranking(a: dict[str, Any]) -> str:
    rows = []
    for r in a.get("ranking") or []:
        rows.append(
            [
                e(r.get("group", "–")),
                e(r.get("model", "?")),
                num(r.get("strength"), 2),
                f"[{num(r.get('lo'), 2)}; {num(r.get('hi'), 2)}]",
            ]
        )
    if not rows:
        return '<p class="mut">Kein Ranking verfügbar.</p>'
    return "<p>Gleiche Gruppe = nicht unterscheidbar (überlappende Intervalle).</p>" + _table(
        ["Gruppe", "Modell", "Stärke (Bradley-Terry)", "95-%-Intervall"], rows, {2, 3}
    )


def _common(a: dict[str, Any]) -> str:
    c = a.get("common") or {}
    per = c.get("per_model") or {}
    rows = [(m, v.get("accuracy"), v.get("ci_low"), v.get("ci_high")) for m, v in per.items()]
    comp = ", ".join(a.get("comparable_areas") or []) or "–"
    head = (
        f"<p>Gemeinsame Items: <b>{e(c.get('n_items', 0))}</b> "
        f"(vergleichbare Bereiche: {e(comp)}).</p>"
    )
    if not rows:
        return head
    tbl = _table(
        ["Modell", "Genauigkeit", "95-%-KI", "Mittlere Punkte", "KI Punkte"],
        [
            [
                e(m),
                pct(v.get("accuracy")),
                ci(v.get("ci_low"), v.get("ci_high")),
                num(v.get("mean_points"), 3),
                f"[{num(v.get('mp_low'), 3)}; {num(v.get('mp_high'), 3)}]",
            ]
            for m, v in per.items()
        ],
        {1, 2, 3, 4},
    )
    return head + hbar_ci(rows, title="Gemeinsamer Gesamtwert (Genauigkeit)") + tbl


def _pairs(a: dict[str, Any]) -> str:
    rows = []
    for p in a.get("pairs") or []:
        dist = p.get("distinguishable")
        mark = "unterscheidbar" if dist else '<span class="mark">nicht unterscheidbar</span>'
        rows.append(
            [
                e(p.get("a")),
                e(p.get("b")),
                e(p.get("n")),
                pct(p.get("acc_a")),
                pct(p.get("acc_b")),
                f"{num(p.get('diff_points'), 3)} [{num(p.get('diff_lo'), 3)}; "
                f"{num(p.get('diff_hi'), 3)}]",
                f"{e(p.get('b01'))}/{e(p.get('b10'))}",
                num(p.get("p"), 4),
                num(p.get("p_holm"), 4),
                mark,
            ]
        )
    if not rows:
        return '<p class="mut">Keine Paarvergleiche.</p>'
    return _table(
        ["A", "B", "n", "Acc. A", "Acc. B", "Δ Punkte [KI]", "b01/b10", "p", "p (Holm)", "Urteil"],
        rows,
        {2, 3, 4, 5, 6, 7, 8},
    )


def _areas(a: dict[str, Any]) -> str:
    areas = a.get("areas") or {}
    models = list(a.get("models") or [])
    rows: list[list[str]] = []
    values: dict[str, dict[str, Any]] = {}
    for area, per in areas.items():
        values[area] = {}
        for model in models:
            s = per.get(model)
            if s is None:
                continue
            unsupported = s.get("unsupported", 0) or 0
            n = s.get("n", 0) or 0
            graded = (s.get("correct", 0) or 0) + (s.get("wrong", 0) or 0)
            graded += s.get("format_error", 0) or 0
            if unsupported and not graded:
                acc = "nicht unterstützt"
                kiell = "–"
            else:
                acc = pct(s.get("accuracy"))
                kiell = ci(s.get("ci_low"), s.get("ci_high"))
                values[area][model] = (s.get("accuracy"), s.get("ci_low"), s.get("ci_high"))
            expl = s.get("explorative")
            rows.append(
                [
                    e(area),
                    e(model),
                    e(n),
                    acc,
                    kiell,
                    pct(s.get("format_error_share")),
                    e(unsupported),
                    '<span class="mark">explorativ</span>' if expl else "",
                ]
            )
    if not rows:
        return '<p class="mut">Keine Bereichsdaten.</p>'
    chart = grouped_bars(list(areas), models, values)
    tbl = _table(
        [
            "Bereich",
            "Modell",
            "n",
            "Genauigkeit",
            "95-%-KI",
            "Formatfehler",
            "Nicht unterstützt",
            "",
        ],
        rows,
        {2, 3, 4, 5, 6},
    )
    note = (
        '<p class="mut">„explorativ“: zu wenige Items für belastbare Aussagen. '
        "Formatfehler zählen als falsch; ihr Anteil steht separat.</p>"
    )
    return chart + note + tbl


def _notes(a: dict[str, Any]) -> str:
    notes = a.get("notes") or []
    if not notes:
        return '<p class="mut">Keine Hinweise.</p>'
    return "<ul>" + "".join(f"<li>{e(n)}</li>" for n in notes) + "</ul>"


def _med(d: dict[str, Any] | None, digits: int = 1) -> str:
    if not d or d.get("median") is None:
        return "–"
    return f"{num(d['median'], digits)} [{num(d.get('q25'), digits)}; {num(d.get('q75'), digits)}]"


def _cv(*ds: dict[str, Any] | None) -> str:
    parts = []
    for d in ds:
        v = (d or {}).get("cv")
        parts.append("–" if v is None else num(v * 100, 1) + " %")
    return " / ".join(parts)


def _perf(p: PerfInput) -> str:
    m = p.manifest
    rows_in = p.summary.get("rows") or []
    out = [_steckbrief_short(m)]
    if any((r.get("n") or 0) < MIN_PERF_N for r in rows_in):
        out.append(
            '<p class="warn">Warnung: n &lt; 5 – Funktionstest, keine belastbare Messung.</p>'
        )
    rows = []
    for r in rows_in:
        rows.append(
            [
                e(r.get("model")),
                e(r.get("prompt_tokens")),
                e(r.get("output_tokens")),
                e(r.get("n")),
                _med(r.get("prefill_tps")),
                _med(r.get("decode_tps")),
                _med(r.get("ttft_ms")),
                _cv(r.get("prefill_tps"), r.get("decode_tps"), r.get("ttft_ms")),
            ]
        )
    out.append(
        _table(
            [
                "Modell",
                "Prompt",
                "Ausgabe",
                "n",
                "Prefill tok/s Median [IQR]",
                "Decode tok/s Median [IQR]",
                "TTFT ms Median [IQR]",
                "CV Prefill / Decode / TTFT",
            ],
            rows,
            {1, 2, 3, 4, 5, 6, 7},
        )
        if rows
        else '<p class="mut">Keine Messwerte.</p>'
    )
    out.append(
        '<p class="mut">Prefill und Decode getrennt gemessen; Ladezeit ist nicht enthalten.</p>'
    )
    return "".join(out)


def _steckbrief_short(m: dict[str, Any]) -> str:
    return _steckbrief(m)


METHODS = (
    "Genauigkeit: Wilson-Intervall (95 %). Mittlere Punkte: Perzentil-Bootstrap (95 %). "
    "Paarvergleich: exakter McNemar-Test auf diskordanten Paaren mit Holm-Korrektur; "
    "„nicht unterscheidbar“ heißt Holm-p ≥ 0,05. Ranking: Bradley-Terry aus Item-Duellen, "
    "Bootstrap über Items; überlappende Intervalle bilden eine Gruppe. Vergleiche laufen nur "
    "über gemeinsame Items vergleichbarer Bereiche."
)


def _human(h: dict[str, Any]) -> str:
    notes = "".join(f'<p class="mut">{e(n)}</p>' for n in h.get("notes") or [])
    stats = [
        [e(r["model"]), e(r["wins"]), e(r["losses"]), e(r["ties"]), e(r["n"])]
        for r in h.get("per_model") or []
    ]
    rank = [
        [
            e(r["group"]),
            e(r["model"]),
            num(r.get("strength"), 2),
            f"[{num(r.get('lo'), 2)}; {num(r.get('hi'), 2)}]",
        ]
        for r in h.get("ranking") or []
    ]
    return (
        f"<p>Stimmen: {e(h.get('n_votes', 0))} (übersprungen: {e(h.get('n_skipped', 0))}). "
        "Blinde Paarvergleiche; Gleichstand zählt als halber Sieg je Seite.</p>"
        + notes
        + _table(["Modell", "Siege", "Niederlagen", "Gleich", "Stimmen"], stats, {1, 2, 3, 4})
        + _table(["Gruppe", "Modell", "Stärke (Bradley-Terry)", "95-%-Intervall"], rank, {2, 3})
    )


def render_report(
    quality: list[QualityInput],
    perf: list[PerfInput],
    meta: dict[str, Any],
    human: dict[str, Any] | None = None,
) -> str:
    rs = meta.get("rescore") or {}
    if rs.get("done"):
        trans = rs.get("transitions") or {}
        tr = ", ".join(f"{e(k)}: {e(v)}" for k, v in trans.items()) or "keine"
        resc = f"ja; geänderte Urteile: {e(rs.get('changed', 0))}; Übergänge: {tr}"
    else:
        resc = "nein"
    head_rows = [
        ("Erzeugt am", e(meta.get("generated", "–"))),
        ("llmbench-Version", e(meta.get("version", "–"))),
        ("Git-Commit", e(str(meta.get("commit", "–"))[:12])),
        ("Neubewertung", resc),
    ]
    parts = [
        '<!DOCTYPE html><html lang="de"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>llmbench-Bericht</title><style>{CSS}</style></head><body>",
        "<h1>llmbench-Bericht</h1>",
        "<h2>Kopf</h2>",
        _kv(head_rows),
        "<h2>Lauf-Steckbrief</h2>",
    ]
    seen = False
    for q in quality:
        for m in q.manifests:
            parts.append(_steckbrief(m))
            seen = True
    if not seen:
        parts.append('<p class="mut">Kein Qualitätslauf.</p>')
    for i, q in enumerate(quality):
        suffix = f" ({i + 1})" if len(quality) > 1 else ""
        a = q.analysis
        parts += [
            f"<h2>Ranking{e(suffix)}</h2>",
            _ranking(a),
            f"<h2>Gemeinsamer Gesamtwert{e(suffix)}</h2>",
            _common(a),
            f"<h2>Paarvergleiche{e(suffix)}</h2>",
            _pairs(a),
            f"<h2>Bereiche{e(suffix)}</h2>",
            _areas(a),
            f"<h2>Hinweise{e(suffix)}</h2>",
            _notes(a),
        ]
    if not quality:
        for h in ("Ranking", "Gemeinsamer Gesamtwert", "Paarvergleiche", "Bereiche", "Hinweise"):
            parts.append(f'<h2>{h}</h2><p class="mut">Kein Qualitätslauf.</p>')
    parts.append("<h2>Geschwindigkeit</h2>")
    if perf:
        parts += [_perf(p) for p in perf]
    else:
        parts.append('<p class="mut">Kein Perf-Lauf.</p>')
    if human and human.get("n_votes", 0) > 0:
        parts += [
            "<h2>Menschliche Bewertung (getrennt von maschinellen Scores)</h2>",
            _human(human),
        ]
    parts += [
        "<h2>Methodik</h2>",
        f"<p>{e(METHODS)}</p>",
        '<hr><p class="mut">Kein Bewertungsmodell; nur maschinell geprüfte Aufgaben.</p>',
        "</body></html>",
    ]
    return "".join(parts)
