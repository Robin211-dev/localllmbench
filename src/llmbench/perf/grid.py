"""Messraster (Prompt-Länge x Ausgabelänge)."""

from __future__ import annotations

from dataclasses import dataclass

PROMPT_TOKENS = (128, 512, 2048, 8192, 16384)
OUTPUT_TOKENS = (128, 512)


@dataclass(frozen=True)
class Cell:
    prompt_tokens: int
    output_tokens: int

    def as_dict(self) -> dict[str, int]:
        return {"prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens}


STANDARD = [Cell(p, o) for p in PROMPT_TOKENS for o in OUTPUT_TOKENS]
SMOKE = [Cell(128, 128), Cell(512, 128)]
GRIDS = {"standard": STANDARD, "smoke": SMOKE}


def get_grid(name: str) -> list[Cell]:
    try:
        return list(GRIDS[name])
    except KeyError:
        raise ValueError(f"Unbekanntes Raster {name!r} (erlaubt: {', '.join(GRIDS)})") from None


def num_ctx_for(grid: list[Cell]) -> int:
    """Ein num_ctx für alle Zellen: max(prompt+output)+1024, auf Vielfaches von 1024 aufgerundet."""
    need = max(c.prompt_tokens + c.output_tokens for c in grid) + 1024
    return -(-need // 1024) * 1024
