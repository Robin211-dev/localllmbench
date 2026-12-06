"""Umgebungsprüfungen (Dependency-Injection für Tests)."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from llmbench import paths, settings
from llmbench.config import ConfigError, load_all
from llmbench.ollama import manifests

Status = Literal["ok", "warn", "fail"]
MIN_FREE_BYTES = 20 * 10**9


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


def check_python(version: tuple[int, int] | None = None) -> Check:
    v = version or (sys.version_info.major, sys.version_info.minor)
    if v == (3, 13):
        return Check("Python", "ok", f"{v[0]}.{v[1]}")
    return Check("Python", "fail", f"Python 3.13 erwartet, gefunden {v[0]}.{v[1]}")


def check_binary(binary: Path | None = None, port: int | None = None) -> Check:
    b = binary if binary is not None else paths.VENDOR_OLLAMA
    p = port if port is not None else settings.get_port()
    if not b.is_file():
        return Check("Ollama-Binary", "fail", f"nicht gefunden: {b}")
    # Ollama bricht ohne $HOME ab; wie scripts/ollama-serve.sh alles im Projekt halten.
    env = {
        "HOME": str(paths.ROOT / ".cache" / "ollama-home"),
        "OLLAMA_HOST": f"{settings.OLLAMA_HOST}:{p}",
        "OLLAMA_MODELS": str(paths.MODELS_DIR),
    }
    try:
        proc = subprocess.run(
            [str(b), "--version"], capture_output=True, text=True, timeout=10, env=env, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Check("Ollama-Binary", "fail", f"Aufruf fehlgeschlagen: {exc}")
    m = re.search(r"client version is (\S+)", proc.stdout + proc.stderr)
    if m:
        return Check("Ollama-Binary", "ok", f"Version {m.group(1)}")
    return Check("Ollama-Binary", "warn", "Version nicht erkennbar")


def check_instance(port: int | None = None, transport: httpx.BaseTransport | None = None) -> Check:
    p = port if port is not None else settings.get_port()
    url = f"{settings.base_url(port=p)}/api/version"
    try:
        with httpx.Client(timeout=2.0, transport=transport) as client:
            r = client.get(url)
            r.raise_for_status()
            version = r.json().get("version", "?")
    except (httpx.HTTPError, ValueError, AttributeError):
        return Check("Ollama-Instanz", "warn", "nicht gestartet – `make serve`")
    return Check("Ollama-Instanz", "ok", f"erreichbar, Version {version}")


def check_budget(models_dir: Path | None = None, budget: int | None = None) -> Check:
    d = models_dir if models_dir is not None else paths.MODELS_DIR
    limit = budget if budget is not None else settings.MODEL_BUDGET_BYTES
    used = manifests.blobs_size(d)
    detail = f"{used / 1e9:.2f} GB von {limit / 1e9:.2f} GB"
    if used > limit:
        return Check("Modellbudget", "fail", detail + " (überschritten)")
    if used >= 0.9 * limit:
        return Check("Modellbudget", "warn", detail + " (über 90 %)")
    return Check("Modellbudget", "ok", detail)


def check_disk(path: Path | None = None, min_free: int = MIN_FREE_BYTES) -> Check:
    p = path if path is not None else paths.ROOT
    free = shutil.disk_usage(p).free
    detail = f"{free / 1e9:.1f} GB frei"
    if free < min_free:
        return Check("Freier Platz", "warn", detail + f" (< {min_free / 1e9:.0f} GB)")
    return Check("Freier Platz", "ok", detail)


def check_config(config_dir: Path | None = None) -> Check:
    try:
        cfg = load_all(config_dir)
    except ConfigError as exc:
        return Check("Config", "fail", str(exc))
    return Check(
        "Config",
        "ok",
        f"{len(cfg.models.models)} Modelle, {len(cfg.presets.presets)} Presets, "
        f"{len(cfg.suites.suites)} Suites",
    )


def check_models_vs_manifests(
    config_dir: Path | None = None, models_dir: Path | None = None
) -> Check:
    name = "Modelle vs. Manifeste"
    try:
        cfg = load_all(config_dir)
    except ConfigError as exc:
        return Check(name, "fail", str(exc))
    d = models_dir if models_dir is not None else paths.MODELS_DIR
    configured = {m.name for m in cfg.models.models}
    local = {m.name for m in manifests.list_models(d)}
    no_manifest = sorted(configured - local)
    not_configured = sorted(local - configured)
    if no_manifest or not_configured:
        parts = []
        if no_manifest:
            parts.append("ohne Manifest: " + ", ".join(no_manifest))
        if not_configured:
            parts.append("nicht in models.yaml: " + ", ".join(not_configured))
        return Check(name, "warn", "; ".join(parts))
    return Check(name, "ok", f"{len(local)} Modelle konsistent")


def run_checks(
    *,
    config_dir: Path | None = None,
    models_dir: Path | None = None,
    binary: Path | None = None,
    port: int | None = None,
    transport: httpx.BaseTransport | None = None,
    project_dir: Path | None = None,
) -> list[Check]:
    checks: list[Callable[[], Check]] = [
        check_python,
        lambda: check_binary(binary, port),
        lambda: check_instance(port, transport),
        lambda: check_budget(models_dir),
        lambda: check_disk(project_dir),
        lambda: check_config(config_dir),
        lambda: check_models_vs_manifests(config_dir, models_dir),
    ]
    return [c() for c in checks]
