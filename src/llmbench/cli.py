"""Kommandozeile."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from llmbench import doctor as doctor_mod
from llmbench import paths
from llmbench.config import ConfigError, load_models
from llmbench.ollama import manifests

app = typer.Typer(help="Lokaler LLM-Benchmark", no_args_is_help=True)
models_app = typer.Typer(help="Modelle verwalten", no_args_is_help=True)
app.add_typer(models_app, name="models")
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
