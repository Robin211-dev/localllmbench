"""Reine SVG-Erzeugung für den Bericht (keine externen Ressourcen, alles escaped)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from html import escape

PALETTE = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9")
NONE_TEXT = "–"


def percent(v: float) -> str:
    """Prozent mit einer Nachkommastelle, deutsches Komma."""
    return f"{v * 100:.1f}".replace(".", ",") + " %"


def _x(s: str) -> str:
    return escape(str(s), quote=True)


def _num(v: float) -> str:
    return f"{v:.1f}"


def _clip(v: float, xmax: float) -> float:
    return max(0.0, min(v, xmax))


def _ticks(xmax: float) -> list[float]:
    return [xmax * i / 4 for i in range(5)]


def hbar_ci(
    rows: Sequence[tuple[str, float | None, float | None, float | None]],
    xmax: float = 1.0,
    fmt: Callable[[float], str] = percent,
    title: str = "Balkendiagramm mit 95-%-Intervallen",
) -> str:
    """Horizontale Balken mit KI-Fehlerbalken und Achse."""
    left, right, rowh, top = 220, 150, 28, 8
    plot = 360
    width = left + plot + right
    height = top + rowh * len(rows) + 34
    sx = plot / xmax if xmax else 1.0
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 {width} {height}" '
        f'width="100%" style="max-width:{width}px" aria-label="{_x(title)}">',
        f"<title>{_x(title)}</title>",
    ]
    axis_y = top + rowh * len(rows)
    for t in _ticks(xmax):
        gx = left + t * sx
        out.append(
            f'<line x1="{_num(gx)}" y1="{top}" x2="{_num(gx)}" y2="{axis_y}" '
            f'stroke="currentColor" stroke-opacity="0.15"/>'
        )
        out.append(
            f'<text x="{_num(gx)}" y="{axis_y + 16}" text-anchor="middle" font-size="11" '
            f'fill="currentColor">{_x(fmt(t))}</text>'
        )
    out.append(
        f'<line x1="{left}" y1="{axis_y}" x2="{left + plot}" y2="{axis_y}" stroke="currentColor"/>'
    )
    for i, (label, value, lo, hi) in enumerate(rows):
        y = top + i * rowh
        cy = y + rowh / 2
        out.append(
            f'<text x="{left - 8}" y="{_num(cy + 4)}" text-anchor="end" font-size="12" '
            f'fill="currentColor">{_x(label)}</text>'
        )
        if value is None:
            out.append(
                f'<text x="{left + 4}" y="{_num(cy + 4)}" font-size="12" '
                f'fill="currentColor">{NONE_TEXT}</text>'
            )
            continue
        color = PALETTE[i % len(PALETTE)]
        w = _clip(value, xmax) * sx
        out.append(
            f'<rect x="{left}" y="{_num(y + 5)}" width="{_num(w)}" height="{rowh - 10}" '
            f'fill="{color}"><title>{_x(label)}: {_x(fmt(value))}</title></rect>'
        )
        txt = fmt(value)
        if lo is not None and hi is not None:
            x1, x2 = left + _clip(lo, xmax) * sx, left + _clip(hi, xmax) * sx
            out.append(
                f'<g stroke="currentColor" stroke-width="1.5">'
                f'<line x1="{_num(x1)}" y1="{_num(cy)}" x2="{_num(x2)}" y2="{_num(cy)}"/>'
                f'<line x1="{_num(x1)}" y1="{_num(cy - 5)}" x2="{_num(x1)}" y2="{_num(cy + 5)}"/>'
                f'<line x1="{_num(x2)}" y1="{_num(cy - 5)}" x2="{_num(x2)}" y2="{_num(cy + 5)}"/>'
                f"</g>"
            )
            txt += f" [{fmt(lo)}; {fmt(hi)}]"
            tx = x2 + 6
        else:
            tx = left + w + 6
        out.append(
            f'<text x="{_num(tx)}" y="{_num(cy + 4)}" font-size="11" '
            f'fill="currentColor">{_x(txt)}</text>'
        )
    out.append("</svg>")
    return "".join(out)


Cell = tuple[float | None, float | None, float | None] | None


def grouped_bars(
    areas: Sequence[str],
    models: Sequence[str],
    values: dict[str, dict[str, Cell]],
    xmax: float = 1.0,
    fmt: Callable[[float], str] = percent,
    title: str = "Genauigkeit je Bereich und Modell",
) -> str:
    """Je Bereich eine Gruppe, je Modell ein Balken; values[area][model] = (wert, lo, hi)."""
    left, plot, bh, gap, top = 150, 420, 14, 14, 30
    gh = bh * max(len(models), 1) + gap
    width = left + plot + 150
    height = top + gh * len(areas) + 30
    sx = plot / xmax if xmax else 1.0
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 {width} {height}" '
        f'width="100%" style="max-width:{width}px" aria-label="{_x(title)}">',
        f"<title>{_x(title)}</title>",
    ]
    for j, m in enumerate(models):  # Legende
        lx = 8 + j * 150
        c = PALETTE[j % len(PALETTE)]
        out.append(f'<rect x="{lx}" y="6" width="10" height="10" fill="{c}"/>')
        out.append(f'<text x="{lx + 14}" y="15" font-size="11" fill="currentColor">{_x(m)}</text>')
    axis_y = top + gh * len(areas)
    for t in _ticks(xmax):
        gx = left + t * sx
        out.append(
            f'<line x1="{_num(gx)}" y1="{top}" x2="{_num(gx)}" y2="{axis_y}" '
            f'stroke="currentColor" stroke-opacity="0.15"/>'
        )
        out.append(
            f'<text x="{_num(gx)}" y="{axis_y + 16}" text-anchor="middle" font-size="11" '
            f'fill="currentColor">{_x(fmt(t))}</text>'
        )
    for i, area in enumerate(areas):
        y0 = top + i * gh
        out.append(
            f'<text x="{left - 8}" y="{_num(y0 + gh / 2)}" text-anchor="end" font-size="12" '
            f'fill="currentColor">{_x(area)}</text>'
        )
        for j, m in enumerate(models):
            y = y0 + j * bh
            cell = values.get(area, {}).get(m)
            v, lo, hi = cell if cell is not None else (None, None, None)
            cy = y + bh / 2
            if v is None:
                out.append(
                    f'<text x="{left + 4}" y="{_num(cy + 4)}" font-size="10" '
                    f'fill="currentColor">{NONE_TEXT}<title>{_x(area)} / {_x(m)}: '
                    f"keine Angabe</title></text>"
                )
                continue
            c = PALETTE[j % len(PALETTE)]
            w = _clip(v, xmax) * sx
            out.append(
                f'<rect x="{left}" y="{_num(y + 1)}" width="{_num(w)}" height="{bh - 2}" '
                f'fill="{c}"><title>{_x(area)} / {_x(m)}: {_x(fmt(v))}</title></rect>'
            )
            if lo is not None and hi is not None:
                x1, x2 = left + _clip(lo, xmax) * sx, left + _clip(hi, xmax) * sx
                out.append(
                    f'<g stroke="currentColor" stroke-width="1.2">'
                    f'<line x1="{_num(x1)}" y1="{_num(cy)}" x2="{_num(x2)}" y2="{_num(cy)}"/>'
                    f'<line x1="{_num(x1)}" y1="{_num(cy - 3)}" '
                    f'x2="{_num(x1)}" y2="{_num(cy + 3)}"/>'
                    f'<line x1="{_num(x2)}" y1="{_num(cy - 3)}" '
                    f'x2="{_num(x2)}" y2="{_num(cy + 3)}"/>'
                    f"</g>"
                )
    out.append(
        f'<line x1="{left}" y1="{axis_y}" x2="{left + plot}" y2="{axis_y}" stroke="currentColor"/>'
    )
    out.append("</svg>")
    return "".join(out)
