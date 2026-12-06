import importlib

import pytest

from llmbench import paths, settings


def test_root_env(monkeypatch, tmp_path):
    monkeypatch.setenv("LLMBENCH_ROOT", str(tmp_path))
    assert paths.find_root() == tmp_path.resolve()
    monkeypatch.delenv("LLMBENCH_ROOT")
    assert (paths.find_root() / "pyproject.toml").is_file()
    importlib.reload(paths)


def test_port(monkeypatch):
    monkeypatch.delenv("LLMBENCH_PORT", raising=False)
    assert settings.get_port() == 11500
    monkeypatch.setenv("LLMBENCH_PORT", "12000")
    assert settings.get_port() == 12000
    for bad in ("abc", "0", "70000"):
        monkeypatch.setenv("LLMBENCH_PORT", bad)
        with pytest.raises(ValueError):
            settings.get_port()


def test_host():
    assert settings.base_url(port=1) == "http://127.0.0.1:1"
    with pytest.raises(ValueError):
        settings.validate_host("example.com")
    with pytest.raises(ValueError):
        settings.base_url("0.0.0.0", 1)
