import http.client
import json
import threading
from urllib.parse import urlencode

import pytest

from llmbench.rating.analysis import analyze_ratings
from llmbench.rating.pairs import build_candidates
from llmbench.rating.server import make_server, serve
from llmbench.rating.store import RatingStore, pair_key


def mkrun(base, name, rows, prompts=None):
    d = base / name
    d.mkdir()
    with (d / "results.jsonl").open("w") as f:
        f.write(json.dumps({"model": "x", "phase": "warmup"}) + "\n")
        for model, item, h, area, content in rows:
            f.write(
                json.dumps(
                    {
                        "model": model,
                        "phase": "item",
                        "item_id": item,
                        "content_hash": h,
                        "area": area,
                        "content": content,
                    }
                )
                + "\n"
            )
    with (d / "items.jsonl").open("w") as f:
        for item in {r[1] for r in rows}:
            f.write(json.dumps({"id": item, "prompt": f"Prompt <{item}>"}) + "\n")
    return d


def rows3():
    r = []
    for m in ("m1", "m2", "m3"):
        r.append((m, "qa/1", "h1", "qa", f"Antwort Nr {len(r)} <b>"))
    r.append(("m1", "qa/2", "h2", "qa", "x"))
    r.append(("m2", "qa/2", "h2other", "qa", "y"))  # anderer Hash
    r.append(("m1", "agentic/1", "h3", "agentic", "t"))
    r.append(("m2", "agentic/1", "h3", "agentic", "t"))
    r.append(("m1", "qa/3", "h4", "qa", "  "))  # leer
    r.append(("m2", "qa/3", "h4", "qa", "z"))
    return r


def test_pairs_exclusions(tmp_path):
    d = mkrun(tmp_path, "r1", rows3())
    c = build_candidates([d], seed=1)
    assert len(c) == 3
    assert {x.item_id for x in c} == {"qa/1"}
    assert c[0].prompt == "Prompt <qa/1>"
    c2 = build_candidates([d], areas=["agentic"], seed=1)
    assert len(c2) == 1 and c2[0].area == "agentic"


def test_pairs_seed_and_rated(tmp_path):
    d = mkrun(tmp_path, "r1", rows3())
    assert build_candidates([d], seed=5) == build_candidates([d], seed=5)
    rated = {pair_key("qa/1", "h1", "m2", "m1")}
    c = build_candidates([d], seed=1, rated=rated)
    assert len(c) == 2
    assert all({x.model_a, x.model_b} != {"m1", "m2"} for x in c)


def test_pairs_multiple_runs(tmp_path):
    d1 = mkrun(tmp_path, "r1", [("m1", "qa/1", "h", "qa", "a")])
    d2 = mkrun(tmp_path, "r2", [("m2", "qa/1", "h", "qa", "b")])
    c = build_candidates([d1, d2])
    assert len(c) == 1 and c[0].run_ids == ("r1", "r2")


def test_store(tmp_path):
    s = RatingStore(tmp_path / "ratings" / "ratings.jsonl")
    assert s.load().records == []
    base = {"run_ids": ["r"], "item_id": "i", "content_hash": "h", "area": "qa"}
    s.append({**base, "model_a": "a", "model_b": "b", "vote": "a"})
    with s.path.open("a") as f:
        f.write("{kaputt\n")
        f.write(json.dumps({"vote": "zzz"}) + "\n")
    s.append({**base, "model_a": "b", "model_b": "a", "vote": "tie"})
    res = s.load()
    assert len(res.records) == 2 and res.broken == 2
    assert "ts_utc" in res.records[0]
    assert s.rated_keys() == {pair_key("i", "h", "a", "b")}
    with pytest.raises(ValueError):
        s.append({**base, "vote": "x"})


@pytest.fixture
def srv(tmp_path):
    d = mkrun(tmp_path, "r1", rows3())
    store = RatingStore(tmp_path / "ratings.jsonl")
    cands = build_candidates([d], seed=3)
    httpd, state = make_server(cands, store, port=0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield httpd, state, store, cands
    httpd.shutdown()
    httpd.server_close()


def req(httpd, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
    headers = {"Content-Type": "application/x-www-form-urlencoded"} if body else {}
    conn.request(method, path, body=body, headers=headers)
    r = conn.getresponse()
    data = r.read().decode()
    loc = r.getheader("Location")
    conn.close()
    return r.status, data, loc


def test_server_get_blind(srv):
    httpd, state, _, cands = srv
    status, body, _ = req(httpd, "GET", "/")
    assert status == 200
    assert "Prompt &lt;qa/1&gt;" in body and "<b>" not in body.replace("<br>", "")
    assert "&lt;b&gt;" in body
    assert cands[0].model_a not in body and cands[0].model_b not in body
    assert 'accesskey="a"' in body and 'accesskey="g"' in body
    assert "0 von 3" in body
    assert "Letzte Stimme" not in body


def test_server_post(srv):
    httpd, state, store, cands = srv
    first = cands[0]
    form = {"pair_id": first.pair_id, "vote": "a"}
    assert req(httpd, "POST", "/vote", urlencode(form))[0] == 403
    assert req(httpd, "POST", "/vote", urlencode({**form, "token": "falsch"}))[0] == 403
    assert store.load().records == []
    status, _, loc = req(httpd, "POST", "/vote", urlencode({**form, "token": state.token}))
    assert status == 303 and loc == "/"
    recs = store.load().records
    assert len(recs) == 1 and recs[0]["vote"] == "a" and recs[0]["model_a"] == first.model_a
    _, body, _ = req(httpd, "GET", "/")
    assert f"A = {first.model_a}, B = {first.model_b}" in body
    # doppelte Stimme für dasselbe Paar wird abgelehnt
    st = req(httpd, "POST", "/vote", urlencode({**form, "token": state.token}))[0]
    assert st == 400
    bad = req(
        httpd, "POST", "/vote", urlencode({"pair_id": "x", "vote": "q", "token": state.token})
    )
    assert bad[0] == 400


def test_server_host_rejected(tmp_path):
    store = RatingStore(tmp_path / "r.jsonl")
    with pytest.raises(ValueError):
        serve([], store, host="0.0.0.0")
    with pytest.raises(ValueError):
        make_server([], store, host="192.168.1.2")


def votes(spec):
    out = []
    for a, b, v in spec:
        out.append({"model_a": a, "model_b": b, "vote": v})
    return out


def test_analysis_dominant_and_ties():
    spec = [("good", "bad", "a")] * 30 + [("bad", "good", "b")] * 30 + [("good", "mid", "a")] * 10
    spec += [("mid", "bad", "a")] * 10 + [("good", "bad", "skip")] * 5
    r = analyze_ratings(votes(spec))
    assert r["ranking"][0]["model"] == "good" and r["ranking"][-1]["model"] == "bad"
    assert r["n_skipped"] == 5 and r["n_votes"] == 80
    assert r["explorative"] is False
    pm = {x["model"]: x for x in r["per_model"]}
    assert pm["good"]["wins"] == 70 and pm["bad"]["losses"] == 70


def test_analysis_tie_explorative():
    r = analyze_ratings(votes([("a", "b", "tie")] * 10))
    assert r["explorative"] is True and r["notes"]
    s = {x["model"]: x["strength"] for x in r["ranking"]}
    assert abs(s["a"] - s["b"]) < 1e-6
    assert {x["group"] for x in r["ranking"]} == {1}
    assert r["per_model"][0]["ties"] == 10
    assert analyze_ratings([])["n_votes"] == 0
