import json

from llmbench.agentic.envs import Dateien, Kalender, Shop, make_env


def j(s):
    return json.loads(s)


def kal():
    return Kalender(
        {
            "termine": {
                "t1": {"titel": "A", "datum": "2026-03-12", "start": "10:00", "ende": "11:00"}
            }
        }
    )


def test_schemas_all_envs():
    for env in (kal(), Shop(), Dateien()):
        for t in env.tools():
            f = t["function"]
            assert t["type"] == "function" and f["description"]
            assert f["parameters"]["type"] == "object"
            for p in f["parameters"]["properties"].values():
                assert p["type"] in {"string", "integer"}


def test_kalender_tools():
    k = kal()
    assert j(k.call("termine_auflisten", {"datum": "2026-03-12"}))["termine"][0]["id"] == "t1"
    assert j(k.call("termine_auflisten", {"datum": "2026-03-13"})) == {"termine": []}
    r = j(
        k.call(
            "termin_anlegen",
            {"titel": "B", "datum": "2026-03-12", "start": "11:00", "ende": "12:00"},
        )
    )
    assert r == {"ok": True, "id": "t2"}
    assert (
        "Konflikt"
        in j(
            k.call(
                "termin_anlegen",
                {"titel": "C", "datum": "2026-03-12", "start": "10:30", "ende": "11:30"},
            )
        )["fehler"]
    )
    assert "ok" in j(
        k.call(
            "termin_verschieben",
            {"id": "t1", "datum": "2026-03-12", "start": "10:00", "ende": "10:30"},
        )
    )
    assert "fehler" in j(
        k.call(
            "termin_verschieben",
            {"id": "t1", "datum": "2026-03-12", "start": "11:30", "ende": "12:30"},
        )
    )
    assert "fehler" in j(
        k.call(
            "termin_verschieben",
            {"id": "t9", "datum": "2026-03-12", "start": "08:00", "ende": "09:00"},
        )
    )
    assert "ok" in j(k.call("termin_loeschen", {"id": "t2"}))
    assert "fehler" in j(k.call("termin_loeschen", {"id": "t2"}))
    assert set(k.state["termine"]) == {"t1"}


def test_kalender_validation():
    k = kal()
    for d, s, e in [
        ("12.03.2026", "08:00", "09:00"),
        ("2026-02-30", "08:00", "09:00"),
        ("2026-03-12", "8:00", "9:00"),
        ("2026-03-12", "09:00", "08:00"),
    ]:
        assert "fehler" in j(
            k.call("termin_anlegen", {"titel": "x", "datum": d, "start": s, "ende": e})
        )
    assert "fehler" in j(
        k.call(
            "termin_anlegen",
            {"titel": " ", "datum": "2026-03-13", "start": "08:00", "ende": "09:00"},
        )
    )


def test_generic_errors():
    k = kal()
    assert "Unbekanntes Tool" in j(k.call("nix", {}))["fehler"]
    assert "Fehlende" in j(k.call("termin_loeschen", {}))["fehler"]
    assert "Unbekannte" in j(k.call("termin_loeschen", {"id": "t1", "x": 1}))["fehler"]
    assert "Typ" in j(k.call("termin_loeschen", {"id": 1}))["fehler"]
    assert "Objekt" in j(k.call("termin_loeschen", "t1"))["fehler"]
    assert (
        "Typ"
        in j(Shop().call("warenkorb_hinzufuegen", {"produkt_id": "p1", "menge": True}))["fehler"]
    )


def shop():
    return Shop(
        {
            "katalog": {
                "p1": {"name": "Kaffee A", "kategorie": "Kaffee", "preis_cent": 500},
                "p2": {"name": "Kaffee B", "kategorie": "Kaffee", "preis_cent": 700},
            },
            "lager": {"p1": 0, "p2": 3},
        }
    )


def test_shop_flow():
    s = shop()
    assert len(j(s.call("produkt_suchen", {"suchbegriff": "KAFFEE"}))["produkte"]) == 2
    assert j(s.call("produkt_suchen", {"suchbegriff": "tee"}))["produkte"] == []
    assert (
        "ausverkauft"
        in j(s.call("warenkorb_hinzufuegen", {"produkt_id": "p1", "menge": 1}))["fehler"]
    )
    assert "fehler" in j(s.call("warenkorb_hinzufuegen", {"produkt_id": "p2", "menge": 4}))
    assert "fehler" in j(s.call("warenkorb_hinzufuegen", {"produkt_id": "p9", "menge": 1}))
    assert "fehler" in j(s.call("warenkorb_hinzufuegen", {"produkt_id": "p2", "menge": 0}))
    assert "fehler" in j(s.call("bestellen", {}))
    s.call("warenkorb_hinzufuegen", {"produkt_id": "p2", "menge": 2})
    assert j(s.call("warenkorb_anzeigen", {})) == {"positionen": {"p2": 2}, "summe_cent": 1400}
    assert "fehler" in j(s.call("warenkorb_hinzufuegen", {"produkt_id": "p2", "menge": 2}))
    assert j(s.call("bestellen", {}))["summe_cent"] == 1400
    assert s.state["lager"]["p2"] == 1 and s.state["warenkorb"] == {}
    assert s.state["bestellungen"] == [{"positionen": {"p2": 2}, "summe_cent": 1400}]


def test_dateien():
    d = Dateien({"dateien": {"/a/x.txt": "hi", "/a/b/y.txt": "yo"}})
    assert j(d.call("auflisten", {"ordner": "/a"}))["eintraege"] == [
        {"name": "b", "typ": "ordner"},
        {"name": "x.txt", "typ": "datei"},
    ]
    assert "fehler" in j(d.call("auflisten", {"ordner": "/zz"}))
    assert j(d.call("lesen", {"pfad": "/a/x.txt"})) == {"inhalt": "hi"}
    assert "fehler" in j(d.call("lesen", {"pfad": "/a/q.txt"}))
    assert "fehler" in j(d.call("lesen", {"pfad": "a/x.txt"}))
    d.call("schreiben", {"pfad": "/n.txt", "inhalt": "neu"})
    assert d.state["dateien"]["/n.txt"] == "neu"
    assert "ok" in j(d.call("verschieben", {"quelle": "/n.txt", "ziel": "/m/n.txt"}))
    assert (
        "existiert"
        in j(d.call("verschieben", {"quelle": "/a/x.txt", "ziel": "/m/n.txt"}))["fehler"]
    )
    assert "fehler" in j(d.call("verschieben", {"quelle": "/nope", "ziel": "/q"}))
    assert "ok" in j(d.call("loeschen", {"pfad": "/m/n.txt"}))
    assert "fehler" in j(d.call("loeschen", {"pfad": "/m/n.txt"}))
    assert set(d.state["dateien"]) == {"/a/x.txt", "/a/b/y.txt"}


def test_fail_once():
    d = Dateien({"dateien": {"/a": "1"}}, fail_once={"loeschen": "Dienst weg"})
    assert j(d.call("loeschen", {"pfad": "/a"})) == {"fehler": "Dienst weg"}
    assert d.state["dateien"] == {"/a": "1"}
    assert "ok" in j(d.call("loeschen", {"pfad": "/a"}))
    assert d.state["dateien"] == {}


def test_make_env_copies_state():
    st = {"dateien": {}}
    e = make_env("dateien", st)
    e.call("schreiben", {"pfad": "/a", "inhalt": "x"})
    assert st == {"dateien": {}}
    try:
        make_env("x", {})
    except ValueError:
        pass
    else:
        raise AssertionError
