#!/usr/bin/env bash
# Startet die isolierte Ollama-Instanz des Projekts (ADR-002). Nichts landet im Home-Verzeichnis.
set -euo pipefail
P="$(cd "$(dirname "$0")/.." && pwd)"
export HOME="$P/.cache/ollama-home"            # Ollama-Schlüssel/Verlauf im Projekt
export OLLAMA_HOST="127.0.0.1:${LLMBENCH_PORT:-11500}"
export OLLAMA_MODELS="$P/models/ollama"
export OLLAMA_MAX_LOADED_MODELS=1               # RAM schonen: nur ein Modell geladen
export OLLAMA_NUM_PARALLEL=1                    # saubere Messung: keine parallelen Anfragen
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-2m}"
export OLLAMA_NOPRUNE=1
exec "$P/vendor/ollama/bin/ollama" serve
