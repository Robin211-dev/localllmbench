import json
from pathlib import Path

import pytest

DIGEST = "sha256:" + "a" * 64


def write_cfg(d: Path, *, models=None, presets=None, suites=None) -> Path:
    import yaml

    d.mkdir(parents=True, exist_ok=True)
    (d / "models.yaml").write_text(
        yaml.safe_dump(models if models is not None else {"models": [{"name": "m:1"}]})
    )
    (d / "presets.yaml").write_text(
        yaml.safe_dump(
            presets
            if presets is not None
            else {
                "presets": {"greedy": {"num_ctx": 1, "num_predict": 1, "temperature": 0, "seed": 1}}
            }
        )
    )
    (d / "suites.yaml").write_text(
        yaml.safe_dump(
            suites
            if suites is not None
            else {
                "suites": {
                    "q": {
                        "version": "1",
                        "preset": "greedy",
                        "areas": [],
                        "repeats": 1,
                        "warmup": 0,
                    }
                }
            }
        )
    )
    return d


def write_manifest(models_dir: Path, name: str, tag: str, cfg=10, layers=(100, 200)) -> Path:
    p = models_dir / "manifests" / "registry.ollama.ai" / "library" / name
    p.mkdir(parents=True, exist_ok=True)
    f = p / tag
    f.write_text(
        json.dumps(
            {
                "config": {"size": cfg, "mediaType": "x"},
                "layers": [{"size": s, "mediaType": "y"} for s in layers],
            }
        )
    )
    return f


@pytest.fixture
def cfg_dir(tmp_path: Path) -> Path:
    return write_cfg(tmp_path / "config")
