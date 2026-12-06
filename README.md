# localllmbench

Lokaler Benchmark für Open-Source-LLMs auf dem eigenen Rechner: Geschwindigkeit, Antwortqualität und Tool-Calling, ehrlich gemessen und vergleichbar. Nachfolger von `offlinebenchmark` (C#/.NET), komplett neu.

Stand: M0–M3b umgesetzt (Geschwindigkeits-Benchmark, Scorer, deutsche Aufgaben, Code-Sandbox); erste GPU-Läufe stehen aus. Plan: [PLAN.md](PLAN.md). Das Projekt-Wiki (Entscheidungen, Befunde) wird nur lokal geführt und ist nicht Teil des Repos; Verweise auf `wiki/` in PLAN.md sind daher hier nicht auflösbar.

## Schnellstart

```sh
make setup   # Abhängigkeiten installieren (uv, projektlokal)
make doctor  # Umgebung prüfen
make check   # lint + typecheck + test
```
