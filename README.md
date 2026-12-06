# localllmbench

Lokaler Benchmark für Open-Source-LLMs auf dem eigenen Rechner: Geschwindigkeit, Antwortqualität und Tool-Calling, ehrlich gemessen und vergleichbar. Nachfolger von `offlinebenchmark` (C#/.NET), komplett neu.

Stand: M0–M6 umgesetzt (Geschwindigkeits-Benchmark, Scorer, deutsche Aufgaben, Code-Sandbox, Tool-Calling, Agentik mit Mock-Umgebungen, langer Kontext, Zusammenfassung, Enthaltung, Injection, Statistik und HTML-Bericht). Bericht erzeugen: `llmbench report <lauf-id>...` (schreibt nach `reports/`). Blinde Paarvergleiche: `llmbench rate <lauf-id>...` (lokal auf 127.0.0.1:11600). Code-Mehrschritt: Suite `code_agentic`. llama.cpp-Expertenmodus: `llmbench expert status` (Binary unter `vendor/llama.cpp/` nötig). Für die Hardware-Angaben im Manifest `config/hardware.example.yaml` nach `config/hardware.yaml` kopieren und ausfüllen.

## Schnellstart

```sh
make setup   # Abhängigkeiten installieren (uv, projektlokal)
make doctor  # Umgebung prüfen
make check   # lint + typecheck + test
```
