"""Config-Schemata und YAML-Lader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from llmbench import paths


class ConfigError(Exception):
    """Ungültige Konfiguration."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelEntry(_Strict):
    name: str
    digest: str | None = None
    quant: str | None = None
    size_bytes: int | None = None
    notes: str | None = None

    @field_validator("digest")
    @classmethod
    def _digest(cls, v: str | None) -> str | None:
        import re

        if v is not None and not re.fullmatch(r"sha256:[0-9a-f]{64}", v):
            raise ValueError("Digest muss 'sha256:' + 64 Hex-Zeichen sein")
        return v


class ModelsFile(_Strict):
    models: list[ModelEntry]

    @model_validator(mode="after")
    def _unique(self) -> ModelsFile:
        seen: set[str] = set()
        for m in self.models:
            if m.name in seen:
                raise ValueError(f"Doppelter Modellname: {m.name}")
            seen.add(m.name)
        return self


class Preset(_Strict):
    num_ctx: int = Field(gt=0)
    num_predict: int = Field(gt=0)
    temperature: float = Field(ge=0)
    seed: int
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    repeat_last_n: int | None = None
    think: bool | None = None


class PresetsFile(_Strict):
    presets: dict[str, Preset]


class Suite(_Strict):
    version: str
    preset: str
    areas: list[str]
    repeats: int = Field(ge=1)
    warmup: int = Field(ge=0)
    items_per_area: int | None = Field(default=None, ge=1)
    seed: int = 20261206


class SuitesFile(_Strict):
    suites: dict[str, Suite]


class AllConfig(_Strict):
    models: ModelsFile
    presets: PresetsFile
    suites: SuitesFile


def _load_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"{path}: nicht lesbar ({exc})") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: ungültiges YAML ({exc})") from exc


def _load[T: BaseModel](path: Path, schema: type[T]) -> T:
    try:
        return schema.model_validate(_load_yaml(path))
    except ValidationError as exc:
        raise ConfigError(f"{path.name}: {exc}") from exc


def load_models(path: Path) -> ModelsFile:
    return _load(path, ModelsFile)


def load_presets(path: Path) -> PresetsFile:
    return _load(path, PresetsFile)


def load_suites(path: Path) -> SuitesFile:
    return _load(path, SuitesFile)


def load_all(config_dir: Path | None = None) -> AllConfig:
    d = config_dir if config_dir is not None else paths.CONFIG_DIR
    models = load_models(d / "models.yaml")
    presets = load_presets(d / "presets.yaml")
    suites = load_suites(d / "suites.yaml")
    for name, suite in suites.suites.items():
        if suite.preset not in presets.presets:
            raise ConfigError(
                f"suites.yaml: Suite '{name}' verweist auf unbekanntes Preset '{suite.preset}'"
            )
    return AllConfig(models=models, presets=presets, suites=suites)
