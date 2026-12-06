"""Projektpfade."""

from __future__ import annotations

import os
from pathlib import Path


def find_root() -> Path:
    """Projektwurzel: Env LLMBENCH_ROOT oder erstes Elternverzeichnis mit pyproject.toml."""
    env = os.environ.get("LLMBENCH_ROOT")
    if env:
        return Path(env).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("Projektwurzel (pyproject.toml) nicht gefunden")


ROOT = find_root()
CONFIG_DIR = ROOT / "config"
MODELS_DIR = ROOT / "models" / "ollama"
VENDOR_OLLAMA = ROOT / "vendor" / "ollama" / "bin" / "ollama"
RUNS_DIR = ROOT / "runs"
LEDGER = RUNS_DIR / "ledger.jsonl"
