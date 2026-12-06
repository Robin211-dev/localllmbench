"""Lokale Ollama-Manifeste lesen."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

REGISTRY_SUBDIR = Path("manifests") / "registry.ollama.ai" / "library"


@dataclass(frozen=True)
class LocalModel:
    name: str  # Name:Tag
    digest: str  # sha256 der Manifestdatei
    size_bytes: int  # config + layers


def read_manifest(path: Path, name: str) -> LocalModel:
    raw = path.read_bytes()
    data = json.loads(raw)
    size = int(data.get("config", {}).get("size", 0))
    size += sum(int(layer.get("size", 0)) for layer in data.get("layers", []))
    return LocalModel(
        name=name, digest="sha256:" + hashlib.sha256(raw).hexdigest(), size_bytes=size
    )


def list_models(models_dir: Path) -> list[LocalModel]:
    root = models_dir / REGISTRY_SUBDIR
    if not root.is_dir():
        return []
    result: list[LocalModel] = []
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for tag in sorted(p for p in model_dir.iterdir() if p.is_file()):
            try:
                result.append(read_manifest(tag, f"{model_dir.name}:{tag.name}"))
            except (OSError, ValueError, AttributeError, TypeError):
                continue
    return result


def blobs_size(models_dir: Path) -> int:
    blobs = models_dir / "blobs"
    if not blobs.is_dir():
        return 0
    return sum(p.stat().st_size for p in blobs.rglob("*") if p.is_file())
