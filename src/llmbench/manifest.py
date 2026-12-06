"""Lauf-Manifest: alles, was zur Reproduktion/Einordnung eines Laufs nötig ist."""

from __future__ import annotations

import json
import os
import platform
import secrets
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from llmbench import __version__, paths
from llmbench.ollama import manifests
from llmbench.ollama.client import OllamaClient


def write_json_atomic(path: Path, data: Any) -> None:
    """Schreibt JSON über temp-Datei + os.replace (nie halb geschriebene Datei)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(now: datetime | None = None) -> str:
    t = now if now is not None else datetime.now(UTC)
    return f"{t.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def load_hardware(path: Path | None = None) -> dict[str, Any] | None:
    p = path if path is not None else paths.CONFIG_DIR / "hardware.yaml"
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


def _git(root: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout


def git_info(root: Path | None = None) -> dict[str, Any] | None:
    r = root if root is not None else paths.ROOT
    head = _git(r, "rev-parse", "HEAD")
    status = _git(r, "status", "--porcelain")
    if head is None or status is None:
        return None
    return {"commit": head.strip(), "dirty": bool(status.strip())}


def model_info(
    client: OllamaClient,
    name: str,
    models_dir: Path | None = None,
    size: int | None = None,
    size_vram: int | None = None,
) -> dict[str, Any]:
    """Modellinfos; size/size_vram explizit (aus ps nach dem Laden) oder aus ps abgefragt."""
    md = models_dir if models_dir is not None else paths.MODELS_DIR
    local = {m.name: m for m in manifests.list_models(md)}
    digest = local[name].digest if name in local else None
    show = client.show(name).model_dump()
    if size is None and size_vram is None:
        for p in client.ps():
            if p.name == name:
                size, size_vram = p.size, p.size_vram
                break
    offload = size_vram < size if size is not None and size_vram is not None else None
    return {
        "name": name,
        "manifest_digest": digest,
        "show": show,
        "size": size,
        "size_vram": size_vram,
        "offload": offload,
    }


def build_manifest(
    *,
    run_id: str,
    kind: str,
    ledger_count: int = 0,
    started_utc: str | None = None,
    hardware: dict[str, Any] | None = None,
    ollama: dict[str, Any] | None = None,
    models: list[dict[str, Any]] | None = None,
    options: dict[str, Any] | None = None,
    preset: str | None = None,
    grid: Any = None,
    seed: int | None = None,
    think: bool | None = None,
    suite: str | None = None,
    suite_version: str | None = None,
    status: str = "running",
    options_effective: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "attempt": ledger_count + 1,
        "kind": kind,
        "started_utc": started_utc or utc_now(),
        "llmbench_version": __version__,
        "python_version": platform.python_version(),
        "platform": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "hardware": hardware if hardware is not None else load_hardware(),
        "git": git_info(),
        "ollama": ollama,
        "models": models or [],
        "status": status,
        "options": options,
        "options_effective": options_effective or {},
        "preset": preset,
        "grid": grid,
        "seed": seed,
        "think": think,
        "suite": suite,
        "suite_version": suite_version,
    }
