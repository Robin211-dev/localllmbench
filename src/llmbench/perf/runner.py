"""Perf-Lauf: Kaltladen, Kalibrierung, Cache-Probe, gemischte Runden."""

from __future__ import annotations

import contextlib
import json
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llmbench.config import Preset
from llmbench.ollama.client import ChatResult, OllamaClient, OllamaError
from llmbench.perf.grid import Cell, num_ctx_for
from llmbench.perf.prompts import make_prompt

FALLBACK_CHARS_PER_TOKEN = 3.0


def preset_options(preset: Preset) -> dict[str, Any]:
    opts: dict[str, Any] = {"temperature": preset.temperature, "seed": preset.seed}
    for key in ("top_k", "top_p", "min_p", "repeat_penalty", "repeat_last_n"):
        value = getattr(preset, key)
        if value is not None:
            opts[key] = value
    return opts


def _ps_match(name: str, digest: str | None, model: str, model_digest: str | None) -> bool:
    if name == model or name == model + ":latest":
        return True
    if digest and model_digest:
        return digest.removeprefix("sha256:") == model_digest.removeprefix("sha256:")
    return False


def _record(
    model: str,
    phase: str,
    rnd: int | None,
    cell: Cell | None,
    nonce: str | None,
    prompt_chars: int,
    r: ChatResult,
) -> dict[str, Any]:
    short = None
    if cell is not None:
        short = r.eval_count is None or r.eval_count < 0.9 * cell.output_tokens
    return {
        "model": model,
        "phase": phase,
        "round": rnd,
        "cell": cell.as_dict() if cell else None,
        "nonce": nonce,
        "prompt_chars": prompt_chars,
        "done_reason": r.done_reason,
        "total_duration_ns": r.total_duration_ns,
        "load_duration_ns": r.load_duration_ns,
        "prompt_eval_count": r.prompt_eval_count,
        "prompt_eval_duration_ns": r.prompt_eval_duration_ns,
        "eval_count": r.eval_count,
        "eval_duration_ns": r.eval_duration_ns,
        "wall_total_ns": r.wall_total_ns,
        "ttft_wall_ns": r.ttft_wall_ns,
        "prefill_tps": r.prefill_tps,
        "decode_tps": r.decode_tps,
        "content_chars": len(r.content),
        "thinking_chars": len(r.thinking),
        "output_short": short,
    }


def run_perf(
    client: OllamaClient,
    models: list[str],
    grid: list[Cell],
    repeats: int,
    warmup: int,
    preset: Preset,
    out_dir: Path,
    rng_seed: int,
    on_result: Callable[[dict[str, Any]], None] | None = None,
    on_model_done: Callable[[str, dict[str, Any]], None] | None = None,
    digests: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Führt den Lauf aus; schreibt jeden Datensatz sofort nach out_dir/perf.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_ctx = num_ctx_for(grid)
    base = preset_options(preset)
    nonce_rng = random.Random(rng_seed)
    info: dict[str, Any] = {"num_ctx": num_ctx, "models": {}}

    with (out_dir / "perf.jsonl").open("a", encoding="utf-8") as fh:

        def emit(rec: dict[str, Any]) -> None:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            if on_result is not None:
                on_result(rec)

        def send(model: str, prompt: str, num_predict: int) -> ChatResult:
            return client.chat(
                model,
                [{"role": "user", "content": prompt}],
                options={**base, "num_ctx": num_ctx, "num_predict": num_predict},
                think=preset.think,
                keep_alive="5m",
            )

        used: set[str] = set()

        def nonce() -> str:
            while True:
                n = f"{nonce_rng.getrandbits(40):010x}"
                if n not in used:
                    used.add(n)
                    return n

        for model in models:
            # tatsächlich gesendete Optionen (num_predict variiert je Anfrage)
            minfo: dict[str, Any] = {"options_effective": {**base, "num_ctx": num_ctx}}
            info["models"][model] = minfo
            client.unload(model)
            try:
                # (2) Kaltladen
                emit(_record(model, "load", None, None, None, 5, send(model, "Hallo", 1)))
                # (6) ps nach dem ersten Request
                hit = next(
                    (
                        p
                        for p in client.ps()
                        if _ps_match(p.name, p.digest, model, (digests or {}).get(model))
                    ),
                    None,
                )
                minfo["size"] = hit.size if hit else None
                minfo["size_vram"] = hit.size_vram if hit else None
                ps_rec: dict[str, Any] = {
                    "model": model,
                    "phase": "ps",
                    "size": minfo["size"],
                    "size_vram": minfo["size_vram"],
                }
                if hit is None:
                    ps_rec["note"] = "kein ps-Treffer"
                emit(ps_rec)
                # (3) Kalibrierung
                n = nonce()
                prompt = make_prompt(4000, rng_seed, n)
                r = send(model, prompt, 1)
                emit(_record(model, "calibrate", None, None, n, len(prompt), r))
                cpt = (
                    len(prompt) / r.prompt_eval_count
                    if r.prompt_eval_count
                    else FALLBACK_CHARS_PER_TOKEN
                )
                minfo["chars_per_token"] = cpt
                # (4) Cache-Probe: identischer Prompt zweimal
                n = nonce()
                prompt = make_prompt(2000, rng_seed, n)
                for _ in range(2):
                    r = send(model, prompt, 8)
                    emit(_record(model, "cache_probe", None, None, n, len(prompt), r))
                # (5) Runden
                for rnd in range(warmup + repeats):
                    order = list(grid)
                    random.Random(rng_seed + rnd).shuffle(order)
                    phase = "warmup" if rnd < warmup else "measure"
                    for cell in order:
                        n = nonce()
                        prompt = make_prompt(round(cell.prompt_tokens * cpt), rng_seed, n)
                        r = send(model, prompt, cell.output_tokens)
                        emit(_record(model, phase, rnd, cell, n, len(prompt), r))
            finally:
                # (7) entladen (Fehler hier dürfen den ursprünglichen nicht überdecken)
                with contextlib.suppress(OllamaError):
                    client.unload(model)
            if on_model_done is not None:
                on_model_done(model, minfo)
    return info
