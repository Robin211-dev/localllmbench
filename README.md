# localllmbench

Lokaler Benchmark für Open-Source-LLMs auf dem eigenen Rechner: Geschwindigkeit, Antwortqualität und Tool-Calling, ehrlich gemessen und vergleichbar. Nachfolger von `offlinebenchmark` (C#/.NET), komplett neu.

Stand: Phase A (Analyse, Plan, Wiki). Noch kein Code. Plan: [PLAN.md](PLAN.md). Wissen: [wiki/index.md](wiki/index.md).

## Schnellstart

```sh
make setup   # Abhängigkeiten installieren (uv, projektlokal)
make doctor  # Umgebung prüfen
make check   # lint + typecheck + test
```
