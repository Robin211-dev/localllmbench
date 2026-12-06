import json

import httpx
import pytest

from llmbench.ollama.client import ChatResult, OllamaClient, OllamaError


def ndjson(*objs):
    return ("\n".join(json.dumps(o) for o in objs) + "\n").encode()


def client_for(handler):
    return OllamaClient(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))


FINAL = {
    "done": True,
    "done_reason": "stop",
    "total_duration": 3_000_000_000,
    "load_duration": 1_000_000_000,
    "prompt_eval_count": 100,
    "prompt_eval_duration": 500_000_000,
    "eval_count": 50,
    "eval_duration": 2_000_000_000,
}


def test_chat_stream_and_ttft():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(
            200,
            content=ndjson(
                {"message": {"role": "assistant", "content": ""}, "done": False},
                {"message": {"thinking": "hm"}, "done": False},
                {"message": {"content": "Hal"}, "done": False},
                {"message": {"content": "lo", "tool_calls": [{"function": {"name": "f"}}]}},
                {"message": {"content": ""}, **FINAL},
            ),
        )

    ticks = iter([100, 700, 1000])
    c = client_for(handler)
    r = c.chat(
        "m",
        [{"role": "user", "content": "x"}],
        options={"a": 1},
        think=False,
        clock=lambda: next(ticks),
    )
    assert seen["stream"] is True and seen["think"] is False and seen["keep_alive"] == "5m"
    assert seen["options"] == {"a": 1}
    assert r.content == "Hallo" and r.thinking == "hm"
    assert r.tool_calls == [{"function": {"name": "f"}}]
    assert r.ttft_wall_ns == 600 and r.wall_total_ns == 900
    assert r.prefill_tps == pytest.approx(200.0)
    assert r.decode_tps == pytest.approx(25.0)
    assert r.done_reason == "stop" and r.load_duration_ns == 1_000_000_000


def test_missing_fields_none():
    def handler(req):
        return httpx.Response(200, content=ndjson({"message": {"content": ""}, "done": True}))

    r = client_for(handler).chat("m", [], options={}, think=None, keep_alive=None)
    assert r.eval_count is None and r.total_duration_ns is None
    assert r.ttft_wall_ns is None
    assert r.prefill_tps is None and r.decode_tps is None


def test_tps_zero_duration():
    r = ChatResult(
        "", "", prompt_eval_count=5, prompt_eval_duration_ns=0, eval_count=5, eval_duration_ns=None
    )
    assert r.prefill_tps is None and r.decode_tps is None


def test_http_error():
    c = client_for(lambda req: httpx.Response(404, json={"error": "nope"}))
    with pytest.raises(OllamaError, match="404"):
        c.chat("m", [], options={}, think=None)
    with pytest.raises(OllamaError):
        c.version()


def test_stream_error_line_and_bad_json():
    c = client_for(lambda req: httpx.Response(200, content=ndjson({"error": "boom"})))
    with pytest.raises(OllamaError, match="boom"):
        c.chat("m", [], options={}, think=None)
    c = client_for(lambda req: httpx.Response(200, content=b"nicht json\n"))
    with pytest.raises(OllamaError):
        c.chat("m", [], options={}, think=None)


def test_connection_error():
    def handler(req):
        raise httpx.ConnectError("weg")

    c = client_for(handler)
    with pytest.raises(OllamaError):
        c.chat("m", [], options={}, think=None)
    with pytest.raises(OllamaError):
        c.ps()


def test_version_ps_show_unload():
    bodies = []

    def handler(req):
        p = req.url.path
        if req.content:
            bodies.append((p, json.loads(req.content)))
        if p.endswith("version"):
            return httpx.Response(200, json={"version": "0.9"})
        if p.endswith("ps"):
            return httpx.Response(
                200, json={"models": [{"name": "a:1", "digest": "d", "size": 10, "size_vram": 8}]}
            )
        if p.endswith("show"):
            return httpx.Response(
                200,
                json={
                    "details": {
                        "family": "llama",
                        "parameter_size": "3B",
                        "quantization_level": "Q4_K_M",
                        "format": "gguf",
                    }
                },
            )
        return httpx.Response(200, json={"done": True})

    c = client_for(handler)
    assert c.version() == "0.9"
    ps = c.ps()
    assert ps[0].size_vram == 8 and ps[0].name == "a:1"
    assert c.show("a:1").quantization_level == "Q4_K_M"
    c.unload("a:1")
    assert any(b == {"model": "a:1", "messages": [], "keep_alive": 0} for _, b in bodies)
    c.close()


def test_bad_json_response():
    c = client_for(lambda req: httpx.Response(200, content=b"x"))
    with pytest.raises(OllamaError):
        c.version()


def test_non_local_url_rejected():
    from llmbench import settings

    with pytest.raises(ValueError):
        settings.base_url(host="10.0.0.1")


def test_client_ignores_proxy_env(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    c = client_for(lambda req: httpx.Response(200, json={"version": "1"}))
    assert c._http.trust_env is False
    assert c.version() == "1"
    assert OllamaClient(base_url="http://127.0.0.1:1")._http.trust_env is False
