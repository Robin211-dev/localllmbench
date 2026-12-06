from typer.testing import CliRunner

from llmbench import cli, doctor
from llmbench.doctor import Check

runner = CliRunner()


def test_doctor_exit(monkeypatch):
    monkeypatch.setattr(doctor, "run_checks", lambda: [Check("a", "ok", "x")])
    assert runner.invoke(cli.app, ["doctor"]).exit_code == 0
    monkeypatch.setattr(doctor, "run_checks", lambda: [Check("a", "fail", "x")])
    assert runner.invoke(cli.app, ["doctor"]).exit_code == 1


def test_stubs():
    for cmd in ("run", "report"):
        r = runner.invoke(cli.app, [cmd])
        assert r.exit_code == 2
        assert "noch nicht implementiert" in r.output


def test_models_list(tmp_path, monkeypatch):
    from conftest import write_cfg, write_manifest

    cfg = write_cfg(tmp_path / "c")
    write_manifest(tmp_path / "m", "m", "1")
    monkeypatch.setattr(cli.paths, "CONFIG_DIR", cfg)
    monkeypatch.setattr(cli.paths, "MODELS_DIR", tmp_path / "m")
    r = runner.invoke(cli.app, ["models", "list"])
    assert r.exit_code == 0
    assert "m:1" in r.output


def test_models_list_bad_config(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.paths, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(cli.paths, "MODELS_DIR", tmp_path)
    assert runner.invoke(cli.app, ["models", "list"]).exit_code == 1
