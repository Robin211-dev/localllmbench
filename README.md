# localllmbench

Lokaler Benchmark für Open-Source-LLMs auf dem eigenen Rechner: Geschwindigkeit, Antwortqualität und Tool-Calling, ehrlich gemessen und vergleichbar. Nachfolger von `offlinebenchmark` (C#/.NET), komplett neu.

Stand: M0–M3b umgesetzt (Geschwindigkeits-Benchmark, Scorer, deutsche Aufgaben, Code-Sandbox); erste GPU-Läufe stehen aus. Für die Hardware-Angaben im Manifest `config/hardware.example.yaml` nach `config/hardware.yaml` kopieren und ausfüllen.

## Schnellstart

```sh
make setup   # Abhängigkeiten installieren (uv, projektlokal)
make doctor  # Umgebung prüfen
make check   # lint + typecheck + test
```
