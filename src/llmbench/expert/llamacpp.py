"""Wrapper für llama-bench und llama-perplexity (KL-Divergenz) auf Ollama-GGUF-Blobs.

Es wird nie etwas heruntergeladen. Das Binary muss der Nutzer selbst unter
vendor/llama.cpp/ ablegen; kein PATH-Lookup.

Formate der Parser: Format unverified gegen echte Version (aus Wissen über llama.cpp).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from llmbench import paths
from llmbench.ollama import manifests

MODEL_MEDIA_TYPE = "application/vnd.ollama.image.model"
SAFE_PATH = "/usr/bin:/bin"


def find_binary(name: str) -> Path | None:
    """Nur vendor/llama.cpp/<name> im Projekt; kein PATH-Lookup."""
    if "/" in name or name in ("", ".", ".."):
        return None
    p = paths.ROOT / "vendor" / "llama.cpp" / name
    return p if p.is_file() else None


def gguf_path(model: str, models_dir: Path | None = None) -> Path:
    """GGUF-Blob des Modells aus dem Ollama-Manifest (Layer mediaType ...image.model)."""
    md = models_dir if models_dir is not None else paths.MODELS_DIR
    mpath = manifests.manifest_path(md, model)
    try:
        data = json.loads(mpath.read_bytes())
    except (OSError, ValueError) as exc:
        raise FileNotFoundError(f"Manifest für {model} nicht lesbar: {mpath}") from exc
    for layer in data.get("layers", []):
        if layer.get("mediaType") == MODEL_MEDIA_TYPE:
            digest = str(layer["digest"])
            return md / "blobs" / digest.replace(":", "-")
    raise ValueError(f"Kein Modell-Layer im Manifest von {model}")


def build_bench_argv(
    binary: Path, gguf: Path, *, n_prompt: int, n_gen: int, repetitions: int, ngl: int = 99
) -> list[str]:
    return [
        str(binary),
        "-m",
        str(gguf),
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-r",
        str(repetitions),
        "-ngl",
        str(ngl),
        "-o",
        "json",
    ]


def parse_bench_json(text: str) -> list[dict[str, Any]]:
    """llama-bench -o json -> je Test {test: pp|tg, n_prompt, n_gen, mean_ts, std_ts}.

    Format unverified gegen echte Version. Vorangestellte Logzeilen werden ignoriert.
    """
    start = text.find("[")
    if start < 0:
        raise ValueError("Kein JSON-Array in der llama-bench-Ausgabe")
    data, _ = json.JSONDecoder().raw_decode(text[start:])
    out: list[dict[str, Any]] = []
    for row in data:
        n_p = int(row.get("n_prompt", 0) or 0)
        n_g = int(row.get("n_gen", 0) or 0)
        kind = "pp" if n_p > 0 and n_g == 0 else "tg" if n_g > 0 and n_p == 0 else "mixed"
        out.append(
            {
                "test": kind,
                "n_prompt": n_p,
                "n_gen": n_g,
                "mean_ts": row.get("avg_ts"),
                "std_ts": row.get("stddev_ts"),
                "samples_ts": row.get("samples_ts"),
            }
        )
    return out


def build_kld_argv(
    binary: Path, gguf: Path, *, base_logits: Path, text_file: Path, ctx: int
) -> list[str]:
    return [
        str(binary),
        "-m",
        str(gguf),
        "-f",
        str(text_file),
        "-c",
        str(ctx),
        "--kl-divergence",
        "--kl-divergence-base",
        str(base_logits),
    ]


_NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
_KLD_PATTERNS = {
    "mean_kld": r"Mean\s+KLD\s*:\s*" + _NUM,
    "median_kld": r"Median\s+KLD\s*:\s*" + _NUM,
    "p99_kld": r"99\.0%\s+KLD\s*:\s*" + _NUM,
    "same_top_p": r"Same top p\s*:\s*" + _NUM,
    "ppl": r"Mean\s+PPL\(Q\)\s*:\s*" + _NUM,
}


def parse_kld_output(text: str) -> dict[str, float | None]:
    """Werte aus llama-perplexity --kl-divergence; fehlende Zeilen -> None.

    Format unverified gegen echte Version. same_top_p in Prozent.
    """
    result: dict[str, float | None] = {}
    for key, pat in _KLD_PATTERNS.items():
        m = re.search(pat, text)
        result[key] = float(m.group(1)) if m else None
    return result


def run_binary(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    """Ohne Shell, mit Timeout und minimaler Umgebung."""
    home = paths.ROOT / ".cache" / "llamacpp-home"
    home.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        shell=False,
        env={"PATH": SAFE_PATH, "HOME": str(home)},
        cwd=str(home),
    )
