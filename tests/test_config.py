import pytest

from conftest import DIGEST, write_cfg
from llmbench import paths
from llmbench.config import ConfigError, load_all


def test_valid(cfg_dir):
    cfg = load_all(cfg_dir)
    assert cfg.models.models[0].name == "m:1"


def test_real_config_valid():
    cfg = load_all(paths.CONFIG_DIR)
    assert {"greedy", "reliability"} <= set(cfg.presets.presets)
    assert cfg.suites.suites["perf"].repeats == 5
    names = [m.name for m in cfg.models.models]
    assert names and len(names) == len(set(names))  # Modellliste ist Nutzerkonfiguration


def test_digest_ok(tmp_path):
    d = write_cfg(tmp_path, models={"models": [{"name": "a", "digest": DIGEST}]})
    assert load_all(d).models.models[0].digest == DIGEST


def test_bad_digest(tmp_path):
    d = write_cfg(tmp_path, models={"models": [{"name": "a", "digest": "sha256:zz"}]})
    with pytest.raises(ConfigError, match="Digest"):
        load_all(d)


def test_unknown_field(tmp_path):
    d = write_cfg(tmp_path, models={"models": [{"name": "a", "foo": 1}]})
    with pytest.raises(ConfigError):
        load_all(d)


def test_duplicate_model(tmp_path):
    d = write_cfg(tmp_path, models={"models": [{"name": "a"}, {"name": "a"}]})
    with pytest.raises(ConfigError, match="Doppelter"):
        load_all(d)


def test_suite_missing_preset(tmp_path):
    s = {
        "suites": {"q": {"version": "1", "preset": "nope", "areas": [], "repeats": 1, "warmup": 0}}
    }
    with pytest.raises(ConfigError, match="unbekanntes Preset"):
        load_all(write_cfg(tmp_path, suites=s))


def test_invalid_values(tmp_path):
    p = {"presets": {"g": {"num_ctx": 0, "num_predict": 1, "temperature": 0, "seed": 1}}}
    with pytest.raises(ConfigError):
        load_all(write_cfg(tmp_path, presets=p))


def test_missing_and_bad_yaml(tmp_path):
    with pytest.raises(ConfigError, match="nicht lesbar"):
        load_all(tmp_path)
    d = write_cfg(tmp_path / "c")
    (d / "models.yaml").write_text("a: [")
    with pytest.raises(ConfigError, match="YAML"):
        load_all(d)
