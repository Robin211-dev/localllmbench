"""Kommandozeile."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from rich.console import Console
from rich.table import Table

from llmbench import doctor as doctor_mod
from llmbench import ledger, manifest, paths, settings
from llmbench.config import ConfigError, load_all, load_models
from llmbench.ollama import manifests
from llmbench.ollama.client import OllamaClient, OllamaError
from llmbench.ollama.instance import OllamaInstance
from llmbench.perf import stats
from llmbench.perf.grid import get_grid, num_ctx_for
from llmbench.perf.runner import preset_options, run_perf

app = typer.Typer(help="Lokaler LLM-Benchmark", no_args_is_help=True)
models_app = typer.Typer(help="Modelle verwalten", no_args_is_help=True)
bench_app = typer.Typer(help="Benchmarks ausführen", no_args_is_help=True)
perf_app = typer.Typer(help="Geschwindigkeitsergebnisse", no_args_is_help=True)
app.add_typer(models_app, name="models")
app.add_typer(bench_app, name="bench")
app.add_typer(perf_app, name="perf")
console = Console()

_STYLE = {"ok": "green", "warn": "yellow", "fail": "red"}


@app.command()
def doctor() -> None:
    """Umgebung prüfen."""
    checks = doctor_mod.run_checks()
    table = Table(title="llmbench doctor")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Details", overflow="fold")
    for c in checks:
        table.add_row(c.name, f"[{_STYLE[c.status]}]{c.status}[/]", c.detail)
    console.print(table)
    if any(c.status == "fail" for c in checks):
        raise typer.Exit(1)


@models_app.command("list")
def models_list() -> None:
    """Lokale Modelle auflisten."""
    local = {m.name: m for m in manifests.list_models(paths.MODELS_DIR)}
    try:
        configured = {m.name for m in load_models(paths.CONFIG_DIR / "models.yaml").models}
    except ConfigError as exc:
        console.print(f"[red]Config ungültig:[/] {exc}")
        raise typer.Exit(1) from exc
    table = Table(title="Modelle")
    table.add_column("Name")
    table.add_column("Größe (GB)", justify="right")
    table.add_column("Manifest-Digest", overflow="fold")
    table.add_column("In models.yaml")
    for name in sorted(set(local) | configured):
        m = local.get(name)
        table.add_row(
            name,
            f"{m.size_bytes / 1e9:.2f}" if m else "-",
            m.digest if m else "-",
            "ja" if name in configured else "nein",
        )
    console.print(table)


@app.command()
def run() -> None:
    """Benchmark ausführen (Stub)."""
    console.print("noch nicht implementiert (M1/M5)")
    raise typer.Exit(2)


@app.command()
def report() -> None:
    """Bericht erzeugen (Stub)."""
    console.print("noch nicht implementiert (M1/M5)")
    raise typer.Exit(2)


@models_app.command("sync")
def models_sync() -> None:
    """digest/size_bytes/quant in models.yaml aus lokalen Manifesten füllen."""
    path = paths.CONFIG_DIR / "models.yaml"
    try:
        mf = load_models(path)
    except ConfigError as exc:
        console.print(f"[red]Config ungültig:[/] {exc}")
        raise typer.Exit(1) from exc
    local = {m.name: m for m in manifests.list_models(paths.MODELS_DIR)}
    for entry in mf.models:
        m = local.get(entry.name)
        if m is None:
            console.print(f"[yellow]Nicht lokal vorhanden:[/] {entry.name}")
            continue
        entry.digest = m.digest
        entry.size_bytes = m.size_bytes
        entry.quant = manifests.read_quant(paths.MODELS_DIR, entry.name)
        console.print(f"{entry.name}: {m.digest[:19]}… {m.size_bytes} Bytes, quant={entry.quant}")
    path.write_text(
        yaml.safe_dump(mf.model_dump(), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


@perf_app.command("show")
def perf_show(run_dir: Annotated[Path, typer.Argument(help="Lauf-Verzeichnis")]) -> None:
    """Zusammenfassung eines Perf-Laufs anzeigen."""
    summary_file = run_dir / "summary.json"
    if summary_file.is_file():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
    elif (run_dir / "perf.jsonl").is_file():
        summary = stats.summarize(stats.load_records(run_dir / "perf.jsonl"))
    else:
        console.print(f"[red]Weder summary.json noch perf.jsonl in {run_dir}[/]")
        raise typer.Exit(1)
    console.print(stats.render_table(summary))


@bench_app.command("perf")
def bench_perf(
    models: Annotated[str | None, typer.Option(help="Kommagetrennte Modelle")] = None,
    grid: Annotated[str, typer.Option(help="standard oder smoke")] = "standard",
    repeats: Annotated[int | None, typer.Option(help="Wiederholungen (Default: Suite)")] = None,
    warmup: Annotated[int | None, typer.Option(help="Warmup-Runden (Default: Suite)")] = None,
    port: Annotated[int | None, typer.Option(help="Port der Ollama-Instanz")] = None,
    out_dir: Annotated[Path | None, typer.Option(help="Ausgabeverzeichnis (Default runs/)")] = None,
    no_ledger: Annotated[bool, typer.Option("--no-ledger", help="Kein Ledger-Eintrag")] = False,
) -> None:
    """Geschwindigkeits-Benchmark (Perf-Raster) ausführen."""
    names = [m.strip() for m in models.split(",") if m.strip()] if models else None
    base = out_dir if out_dir is not None else paths.RUNS_DIR
    ledger_path = base / "ledger.jsonl"
    run_id = manifest.new_run_id()
    run_dir = base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)  # Fehler hier: kein Ledger (kein Laufordner)
    started = manifest.utc_now()
    attempt_base = ledger.count(ledger_path)
    status = "running"
    error: str | None = None
    model_names: list[str] = names or []
    git_commit: str | None = None
    ready = False
    ollama_info: dict[str, Any] | None = None
    minfos: list[dict[str, Any]] = []
    effective: dict[str, Any] = {}

    try:
        try:
            cfg = load_all()
            cells = get_grid(grid)
        except (ConfigError, ValueError) as exc:
            error = str(exc)
            console.print(f"[red]Fehler:[/] {exc}")
            raise typer.Exit(1) from exc
        suite = cfg.suites.suites["perf"]
        preset = cfg.presets.presets[suite.preset]
        model_names = names or [m.name for m in cfg.models.models]
        n_repeats = repeats if repeats is not None else suite.repeats
        n_warmup = warmup if warmup is not None else suite.warmup
        port_ = port if port is not None else settings.get_port()
        options = {**preset_options(preset), "num_ctx": num_ctx_for(cells)}
        grid_info = {
            "name": grid,
            "cells": [c.as_dict() for c in cells],
            "repeats": n_repeats,
            "warmup": n_warmup,
        }

        def snapshot() -> None:
            nonlocal git_commit
            data = manifest.build_manifest(
                run_id=run_id,
                kind="perf",
                ledger_count=attempt_base,
                started_utc=started,
                ollama=ollama_info,
                models=minfos,
                options=options,
                options_effective=effective,
                preset=suite.preset,
                grid=grid_info,
                seed=preset.seed,
                think=preset.think,
                suite="perf",
                suite_version=suite.version,
                status=status,
            )
            git = data.get("git")
            git_commit = git["commit"] if git else None
            manifest.write_json_atomic(run_dir / "manifest.json", data)

        ready = True
        snapshot()
        digests = {m.name: m.digest for m in manifests.list_models(paths.MODELS_DIR)}

        with OllamaInstance(port_, log_path=run_dir / "ollama.log") as inst:
            client = OllamaClient(base_url=settings.base_url(port=port_))
            try:
                ollama_info = {
                    "version": client.version(),
                    "env": inst.env_snapshot(),
                    "backend": inst.backend(),
                }
                snapshot()
                console.print(f"Lauf {run_id}: {len(model_names)} Modell(e), Raster {grid}")

                def on_model_done(name: str, ps: dict[str, Any]) -> None:
                    assert ollama_info is not None
                    ollama_info["backend"] = inst.backend()
                    effective[name] = ps.get("options_effective")
                    try:
                        minfos.append(
                            manifest.model_info(
                                client,
                                name,
                                paths.MODELS_DIR,
                                size=ps.get("size"),
                                size_vram=ps.get("size_vram"),
                            )
                        )
                    except OllamaError as exc:
                        minfos.append({"name": name, "error": str(exc)})
                    snapshot()

                run_perf(
                    client,
                    model_names,
                    cells,
                    n_repeats,
                    n_warmup,
                    preset,
                    run_dir,
                    preset.seed,
                    on_model_done=on_model_done,
                    digests=digests,
                )
            finally:
                if ollama_info is not None:
                    ollama_info["backend"] = inst.backend()
                client.close()
        summary = stats.summarize(stats.load_records(run_dir / "perf.jsonl"))
        stats.write_summary(run_dir / "summary.json", summary)
        console.print(stats.render_table(summary))
        status = "ok"
    except KeyboardInterrupt:
        status = "aborted"
        error = "KeyboardInterrupt"
        raise
    except typer.Exit:
        status = "failed"
        raise
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if ready:
            snapshot()
        if not no_ledger:
            ledger.append(
                {
                    "run_id": run_id,
                    "attempt": attempt_base + 1,
                    "kind": "perf",
                    "suite": "perf",
                    "models": model_names,
                    "status": status,
                    "error": error,
                    "started_utc": started,
                    "finished_utc": manifest.utc_now(),
                    "git_commit": git_commit,
                    "dir": str(run_dir),
                },
                ledger_path,
            )
