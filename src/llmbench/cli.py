"""Kommandozeile."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from llmbench import doctor as doctor_mod
from llmbench import ledger, manifest, paths, settings
from llmbench.agentic.reference import check_agentic_reference
from llmbench.config import ConfigError, load_all, load_models
from llmbench.ollama import manifests
from llmbench.ollama.client import OllamaClient, OllamaError
from llmbench.ollama.instance import OllamaInstance
from llmbench.perf import stats
from llmbench.perf.grid import get_grid, num_ctx_for
from llmbench.perf.runner import preset_options, run_perf
from llmbench.runner import summary as qsummary
from llmbench.runner.quality import load_done, quality_options, run_quality
from llmbench.tasks import registry
from llmbench.tasks.base import Item, check_reference

app = typer.Typer(help="Lokaler LLM-Benchmark", no_args_is_help=True)
models_app = typer.Typer(help="Modelle verwalten", no_args_is_help=True)
bench_app = typer.Typer(help="Benchmarks ausführen", no_args_is_help=True)
perf_app = typer.Typer(help="Geschwindigkeitsergebnisse", no_args_is_help=True)
app.add_typer(models_app, name="models")
app.add_typer(bench_app, name="bench")
app.add_typer(perf_app, name="perf")
quality_app = typer.Typer(help="Qualitätsergebnisse", no_args_is_help=True)
tasks_app = typer.Typer(help="Aufgaben verwalten", no_args_is_help=True)
app.add_typer(quality_app, name="quality")
app.add_typer(tasks_app, name="tasks")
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


def _resolve_run(run_dir: Path) -> Path:
    """Nackte Lauf-ID (z. B. 20261206-175255-a7fd) unter runs/ auflösen."""
    if not run_dir.exists() and len(run_dir.parts) == 1:
        cand = paths.RUNS_DIR / run_dir
        if cand.is_dir():
            return cand
    return run_dir


@perf_app.command("show")
def perf_show(run_dir: Annotated[Path, typer.Argument(help="Lauf-Verzeichnis")]) -> None:
    """Zusammenfassung eines Perf-Laufs anzeigen."""
    run_dir = _resolve_run(run_dir)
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


def _items_text(items: list[Item]) -> str:
    return "".join(json.dumps(it.to_dict(), ensure_ascii=False) + "\n" for it in items)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


@bench_app.command("quality")
def bench_quality(
    suite: Annotated[str | None, typer.Option(help="quick oder standard")] = None,
    models: Annotated[str | None, typer.Option(help="Kommagetrennte Modelle")] = None,
    seed: Annotated[int | None, typer.Option(help="Seed (überschreibt die Suite)")] = None,
    areas: Annotated[str | None, typer.Option(help="Bereichsfilter, kommagetrennt")] = None,
    port: Annotated[int | None, typer.Option(help="Port der Ollama-Instanz")] = None,
    out_dir: Annotated[Path | None, typer.Option(help="Ausgabeverzeichnis (Default runs/)")] = None,
    no_ledger: Annotated[bool, typer.Option("--no-ledger", help="Kein Ledger-Eintrag")] = False,
    resume: Annotated[Path | None, typer.Option(help="Laufordner fortsetzen")] = None,
) -> None:
    """Qualitäts-Benchmark (Aufgaben je Bereich) ausführen."""
    names = _split(models)
    if resume is not None:
        run_dir = resume
        base = out_dir if out_dir is not None else run_dir.parent
        run_id = run_dir.name
        if not run_dir.is_dir():
            console.print(f"[red]Laufordner fehlt:[/] {run_dir}")
            raise typer.Exit(1)
    else:
        base = out_dir if out_dir is not None else paths.RUNS_DIR
        run_id = manifest.new_run_id()
        run_dir = base / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = base / "ledger.jsonl"
    started = manifest.utc_now()
    attempt_base = ledger.count(ledger_path)
    status = "running"
    error: str | None = None
    model_names: list[str] = names or []
    suite_name = suite or "quick"
    git_commit: str | None = None
    ready = False
    ollama_info: dict[str, Any] | None = None
    minfos: list[dict[str, Any]] = []
    effective: dict[str, Any] = {}
    grid_info: dict[str, Any] = {}
    options: dict[str, Any] = {}
    seed_: int | None = seed
    suite_version: str | None = None
    preset_name: str | None = None
    think: bool | None = None

    def snapshot() -> None:
        nonlocal git_commit
        data = manifest.build_manifest(
            run_id=run_id,
            kind="quality",
            ledger_count=attempt_base,
            started_utc=started,
            ollama=ollama_info,
            models=minfos,
            options=options,
            options_effective=effective,
            preset=preset_name,
            grid=grid_info,
            seed=seed_,
            think=think,
            suite=suite_name,
            suite_version=suite_version,
            status=status,
        )
        git = data.get("git")
        git_commit = git["commit"] if git else None
        manifest.write_json_atomic(run_dir / "manifest.json", data)

    try:
        try:
            old: dict[str, Any] = {}
            if resume is not None and (run_dir / "manifest.json").is_file():
                old = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                if suite is None and old.get("suite"):
                    suite_name = old["suite"]
                if seed_ is None:
                    seed_ = old.get("seed")
                if names is None:
                    model_names = list((old.get("grid") or {}).get("models_requested") or [])
            cfg = load_all()
            if suite_name not in cfg.suites.suites or suite_name == "perf":
                raise ConfigError(f"Unbekannte Qualitäts-Suite: {suite_name}")
            suite_cfg = cfg.suites.suites[suite_name]
            preset_name = suite_cfg.preset
            preset = cfg.presets.presets[preset_name]
            think = preset.think
            suite_version = suite_cfg.version
            if seed_ is None:
                seed_ = suite_cfg.seed
            items = registry.load_suite(suite_cfg, seed_, _split(areas))
            if not items:
                raise ValueError("Keine Items geladen (Generatoren/Aufgabendateien fehlen?)")
            text = _items_text(items)
            digest = _sha(text)
            items_file = run_dir / "items.jsonl"
            if resume is not None and items_file.is_file():
                old_digest = _sha(items_file.read_text(encoding="utf-8"))
                if old_digest != digest:
                    raise ValueError(
                        f"items.jsonl stimmt nicht überein (Lauf {old_digest[:12]}…, "
                        f"jetzt {digest[:12]}…); Fortsetzen nicht möglich"
                    )
            else:
                items_file.write_text(text, encoding="utf-8")
            model_names = model_names or [m.name for m in cfg.models.models]
        except (ConfigError, ValueError, OSError) as exc:
            error = str(exc)
            console.print(f"[red]Fehler:[/] {exc}")
            raise typer.Exit(1) from exc
        port_ = port if port is not None else settings.get_port()
        options = quality_options(preset)
        effective = {m: dict(options) for m in model_names}
        grid_info = {
            "items_per_area": dict(Counter(it.area for it in items)),
            "items_total": len(items),
            "items_sha256": digest,
            "suite_items_per_area": suite_cfg.items_per_area,
            "models_requested": model_names,
            "resumed": resume is not None,
        }
        done = load_done(run_dir / "results.jsonl") if resume is not None else None
        ready = True
        snapshot()

        with OllamaInstance(port_, log_path=run_dir / "ollama.log") as inst:
            client = OllamaClient(base_url=settings.base_url(port=port_))
            try:
                ollama_info = {
                    "version": client.version(),
                    "env": inst.env_snapshot(),
                    "backend": inst.backend(),
                }
                for name in model_names:
                    try:
                        minfos.append(manifest.model_info(client, name, paths.MODELS_DIR))
                    except OllamaError as exc:
                        minfos.append({"name": name, "error": str(exc)})
                snapshot()
                console.print(
                    f"Lauf {run_id}: {len(model_names)} Modell(e), {len(items)} Items, "
                    f"Suite {suite_name}"
                )
                run_quality(client, model_names, items, preset, run_dir, done=done)
            finally:
                if ollama_info is not None:
                    ollama_info["backend"] = inst.backend()
                client.close()
        summ = qsummary.load_summary(run_dir)
        qsummary.write_summary(run_dir / "summary.json", summ)
        console.print(qsummary.render_table(summ))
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
                    "kind": "quality",
                    "suite": suite_name,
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


@quality_app.command("show")
def quality_show(run_dir: Annotated[Path, typer.Argument(help="Lauf-Verzeichnis")]) -> None:
    """Zusammenfassung eines Qualitätslaufs anzeigen."""
    run_dir = _resolve_run(run_dir)
    if not (run_dir / "results.jsonl").is_file():
        console.print(f"[red]Keine results.jsonl in {run_dir}[/]")
        raise typer.Exit(1)
    console.print(qsummary.render_table(qsummary.load_summary(run_dir)))


def _tasks_for(suite: str | None) -> list[Item]:
    if suite is None:
        items: list[Item] = []
        for area in registry.available_areas():
            items += registry.load_area(area, 20261206, None)
        return items
    cfg = load_all()
    if suite not in cfg.suites.suites:
        raise ConfigError(f"Unbekannte Suite: {suite}")
    return registry.load_suite(cfg.suites.suites[suite])


@tasks_app.command("list")
def tasks_list(
    suite: Annotated[str | None, typer.Option(help="Nur Items dieser Suite")] = None,
) -> None:
    """Anzahl der Aufgaben je Bereich, Subtyp und Quelle."""
    try:
        items = _tasks_for(suite)
    except (ConfigError, ValueError) as exc:
        console.print(f"[red]Fehler:[/] {exc}")
        raise typer.Exit(1) from exc
    counts = Counter((it.area, it.subtype, it.source) for it in items)
    table = Table(title="Aufgaben")
    for col in ("Bereich", "Subtyp", "Quelle"):
        table.add_column(col)
    table.add_column("Anzahl", justify="right")
    for (area, subtype, source), n in sorted(counts.items()):
        table.add_row(area, subtype, source, str(n))
    table.add_row("gesamt", "", "", str(len(items)))
    console.print(table)


@tasks_app.command("validate")
def tasks_validate(
    suite: Annotated[str | None, typer.Option(help="Nur Items dieser Suite")] = None,
) -> None:
    """Prüft, dass die Referenzantwort jedes Items als correct bewertet wird."""
    try:
        items = _tasks_for(suite)
    except (ConfigError, ValueError) as exc:
        console.print(f"[red]Fehler:[/] {exc}")
        raise typer.Exit(1) from exc
    bad: list[str] = []
    for it in items:
        try:
            if it.meta.get("agent"):
                check_agentic_reference(it)
            else:
                check_reference(it)
        except (AssertionError, ValueError) as exc:
            bad.append(f"{it.id}: {exc}")
    for line in bad:
        console.print(f"[red]FEHLER[/] {escape(line)}", highlight=False)
    console.print(f"{len(items)} Items geprüft, {len(bad)} Fehler")
    if bad:
        raise typer.Exit(1)
