import json
import statistics

import pytest

from llmbench.config import Preset
from llmbench.ollama.client import ChatResult, OllamaError, PsEntry
from llmbench.perf import stats
from llmbench.perf.grid import SMOKE, STANDARD, Cell, get_grid, num_ctx_for
from llmbench.perf.prompts import SUFFIX, make_prompt
from llmbench.perf.runner import preset_options, run_perf


def test_prompts():
    a = make_prompt(2000, 1, "abc")
    assert a == make_prompt(2000, 1, "abc")
    assert a.startswith("Notiz abc:") and a.endswith(SUFFIX)
    assert len(a) == 2000
    assert make_prompt(2000, 1, "xyz") != a
    assert make_prompt(2000, 2, "abc") != a
    assert len(make_prompt(10, 1, "n")) > 10  # Minimum: Präfix + Schluss
    assert any(ch in make_prompt(5000, 3, "n") for ch in "äöüß")


def test_grid():
    assert len(STANDARD) == 10 and [Cell(128, 128), Cell(512, 128)] == SMOKE
    assert get_grid("smoke") == SMOKE
    with pytest.raises(ValueError):
        get_grid("x")
    assert num_ctx_for(SMOKE) == 2048  # 512+128+1024=1664 -> 2048
    assert num_ctx_for(STANDARD) == 18432  # 16384+512+1024=17920 -> 18432


PRESET = Preset(
    num_ctx=1,
    num_predict=1,
    temperature=0,
    seed=7,
    top_k=5,
    top_p=0.9,
    min_p=0.0,
    repeat_penalty=1.0,
    repeat_last_n=64,
    think=False,
)


class FakeClient:
    def __init__(self, fail_at=None):
        self.calls = []
        self.fail_at = fail_at

    def unload(self, model):
        self.calls.append(("unload", model))

    def ps(self):
        return [PsEntry(name="x"), PsEntry(name="m", size=100, size_vram=100)]

    def chat(self, model, messages, *, options, think, keep_alive="5m", tools=None, clock=None):
        n = len(self.calls)
        self.calls.append(("chat", model, messages[0]["content"], options, think))
        if self.fail_at == n:
            raise OllamaError("kaputt")
        prompt = messages[0]["content"]
        np_ = options["num_predict"]
        return ChatResult(
            "x" * 10,
            "",
            done_reason="stop",
            total_duration_ns=900,
            prompt_eval_count=len(prompt) // 4 if prompt != "Hallo" else 3,
            prompt_eval_duration_ns=1_000_000_000,
            eval_count=np_,
            eval_duration_ns=2_000_000_000,
            wall_total_ns=1000,
            ttft_wall_ns=5_000_000,
        )


def test_run_perf(tmp_path):
    fc = FakeClient()
    seen = []
    info = run_perf(
        fc,
        ["m"],
        SMOKE,
        repeats=2,
        warmup=1,
        preset=PRESET,
        out_dir=tmp_path,
        rng_seed=7,
        on_result=seen.append,
    )
    lines = [json.loads(x) for x in (tmp_path / "perf.jsonl").read_text().splitlines()]
    assert len(lines) == len(seen)
    phases = [r["phase"] for r in lines]
    assert phases[:2] == ["load", "ps"]
    assert phases[2:5] == ["calibrate", "cache_probe", "cache_probe"]
    assert phases[5:] == ["warmup"] * 2 + ["measure"] * 4
    probes = [r for r in lines if r["phase"] == "cache_probe"]
    assert probes[0]["nonce"] == probes[1]["nonce"]
    assert lines[0]["nonce"] is None
    assert info["models"]["m"]["options_effective"]["num_ctx"] == 2048
    assert info["models"]["m"]["options_effective"]["repeat_last_n"] == 64
    nonces = [r["nonce"] for r in lines if r["phase"] in ("warmup", "measure")]
    assert len(set(nonces)) == len(nonces)
    assert fc.calls[0] == ("unload", "m") and fc.calls[-1] == ("unload", "m")
    chats = [c for c in fc.calls if c[0] == "chat"]
    assert all(c[3]["num_ctx"] == 2048 and c[3]["top_k"] == 5 and c[4] is False for c in chats)
    assert chats[0][3]["num_predict"] == 1 and chats[0][2] == "Hallo"
    meas = [r for r in lines if r["phase"] == "measure"]
    assert all("content" not in r and r["content_chars"] == 10 for r in meas)
    assert not any(r["output_short"] for r in meas)
    # chars_per_token = 4000/1000 = 4 -> Prompt 128*4 bzw. 512*4 Zeichen
    assert info["models"]["m"]["chars_per_token"] == pytest.approx(4.0)
    assert {r["prompt_chars"] for r in meas} == {512, 2048}
    assert info["models"]["m"]["size_vram"] == 100
    for rnd in range(3):
        cells = sorted(r["cell"]["prompt_tokens"] for r in lines if r.get("round") == rnd)
        assert cells == [128, 512]
    s = stats.summarize(lines)
    assert [r["n"] for r in s["rows"]] == [2, 2]  # Warmup ausgeschlossen


def test_run_perf_error_still_unloads_and_keeps_written(tmp_path):
    fc = FakeClient(fail_at=3)
    with pytest.raises(OllamaError):
        run_perf(fc, ["m"], SMOKE, 1, 0, PRESET, tmp_path, 1)
    assert fc.calls[-1] == ("unload", "m")
    assert len((tmp_path / "perf.jsonl").read_text().splitlines()) >= 2


def test_preset_options():
    assert preset_options(PRESET) == {
        "temperature": 0,
        "seed": 7,
        "top_k": 5,
        "top_p": 0.9,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "repeat_last_n": 64,
    }
    bare = Preset(num_ctx=1, num_predict=1, temperature=0, seed=1)
    assert preset_options(bare) == {"temperature": 0, "seed": 1}


def rec(model="m", pt=128, ot=128, phase="measure", pre=100.0, dec=10.0, ttft=1e6, **kw):
    r = {
        "model": model,
        "phase": phase,
        "cell": {"prompt_tokens": pt, "output_tokens": ot},
        "prefill_tps": pre,
        "decode_tps": dec,
        "ttft_wall_ns": ttft,
        "prompt_eval_count": 130,
        "eval_count": 128,
        "output_short": False,
        "total_duration_ns": 90,
        "wall_total_ns": 100,
    }
    r.update(kw)
    return r


def test_stats_known_numbers(tmp_path):
    recs = [rec(dec=d) for d in (10.0, 20.0, 30.0, 40.0)]
    recs.append(rec(phase="warmup", dec=999.0))
    recs.append({"model": "m", "phase": "load", "cell": None})
    recs.append(rec(output_short=True, dec=None, ttft=None, total_duration_ns=None))
    s = stats.summarize(recs)
    row = s["rows"][0]
    assert row["n"] == 5
    assert row["n_missing_decode"] == 1 and row["n_missing_prefill"] == 0
    assert row["n_not_length"] == 5
    d = row["decode_tps"]
    assert d["median"] == 25.0 and d["q25"] == 17.5 and d["q75"] == 32.5
    assert d["cv"] == pytest.approx(statistics.stdev([10, 20, 30, 40]) / 25)
    assert row["output_short_share"] == pytest.approx(0.2)
    assert row["plausibility_median"] == pytest.approx(0.9)
    assert row["prompt_eval_count_median"] == 130
    assert row["ttft_ms"]["median"] == 1.0
    p = tmp_path / "s.json"
    stats.write_summary(p, s)
    assert json.loads(p.read_text())["rows"][0]["n"] == 5
    assert stats.render_table(s).row_count == 1


def test_stats_single_and_empty():
    s = stats.summarize([rec()])
    assert s["rows"][0]["decode_tps"]["cv"] is None
    assert s["rows"][0]["n_missing_prefill"] == 0 and s["rows"][0]["n_not_length"] == 1
    assert s["rows"][0]["decode_tps"]["q25"] == 10.0
    s2 = stats.summarize([rec(dec=None, pre=None, ttft=None, total_duration_ns=None)])
    assert s2["rows"][0]["decode_tps"]["median"] is None
    assert stats.render_table(s2).row_count == 1
    assert stats.summarize([])["rows"] == []


def test_load_records(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps(rec()) + "\n\n")
    assert len(stats.load_records(p)) == 1


class FailUnloadClient(FakeClient):
    def unload(self, model):
        self.calls.append(("unload", model))
        if len([c for c in self.calls if c[0] == "unload"]) >= 2:
            raise OllamaError("unload kaputt")


def test_unload_error_does_not_mask_original(tmp_path):
    fc = FailUnloadClient(fail_at=3)
    with pytest.raises(OllamaError, match="^kaputt$"):
        run_perf(fc, ["m"], SMOKE, 1, 0, PRESET, tmp_path, 1)


class PsClient(FakeClient):
    def __init__(self, entries):
        super().__init__()
        self.entries = entries

    def ps(self):
        return self.entries


def _ps_records(tmp_path, entries, model="m", digests=None):
    run_perf(PsClient(entries), [model], SMOKE, 1, 0, PRESET, tmp_path, 1, digests=digests)
    lines = [json.loads(x) for x in (tmp_path / "perf.jsonl").read_text().splitlines()]
    return [r for r in lines if r["phase"] == "ps"]


def test_ps_no_match_recorded(tmp_path):
    (rec_,) = _ps_records(tmp_path, [PsEntry(name="other", size=1, size_vram=1)])
    assert rec_["size"] is None and rec_["size_vram"] is None
    assert rec_["note"] == "kein ps-Treffer"


def test_ps_latest_and_digest_match(tmp_path):
    (a,) = _ps_records(tmp_path / "a", [PsEntry(name="m:latest", size=5, size_vram=4)])
    assert a["size"] == 5 and "note" not in a
    (b,) = _ps_records(
        tmp_path / "b",
        [PsEntry(name="alias:1", digest="ab" * 32, size=7, size_vram=7)],
        digests={"m": "sha256:" + "ab" * 32},
    )
    assert b["size"] == 7


def test_nonce_collision_redrawn(tmp_path, monkeypatch):
    import random

    scripted = iter([1, 1, 1, 2])

    class Rng(random.Random):
        def getrandbits(self, k):
            if k == 40:
                return next(scripted, None) or super().getrandbits(k)
            return super().getrandbits(k)

    monkeypatch.setattr("llmbench.perf.runner.random.Random", lambda seed: Rng(seed))
    run_perf(FakeClient(), ["m"], SMOKE, 0, 0, PRESET, tmp_path, 1)
    lines = [json.loads(x) for x in (tmp_path / "perf.jsonl").read_text().splitlines()]
    ns = [r["nonce"] for r in lines if r.get("nonce")]
    # calibrate=1; Kollision (1,1) wird neu gezogen -> cache_probe=2 (zwei Records, ein Nonce)
    assert ns[0] == "0000000001" and ns[1] == ns[2] == "0000000002"
