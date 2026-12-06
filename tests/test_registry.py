import json

import pytest

from llmbench import paths
from llmbench.config import Suite
from llmbench.tasks import registry
from llmbench.tasks.base import Item


def mk(area: str, i: int, source: str = "generator", text: str | None = None) -> Item:
    return Item(
        id=f"{area}/t/{i}",
        area=area,
        subtype="t",
        prompt=text or f"Frage {area} {i}",
        scorer="exact",
        spec={"targets": [str(i)]},
        reference=f"Antwort: {i}",
        source=source,
    )


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "_generator", lambda area: None)
    return tmp_path


def write_hand(root, area, items, name="h.jsonl"):
    d = root / "tasks" / area
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("".join(json.dumps(i.to_dict()) + "\n" for i in items))


def gen_for(area):
    def generate(seed, n):
        return [mk(area, 1000 + k) for k in range(n)]

    return generate


def test_missing_file_no_items(root):
    assert registry.load_area("extraction", 1, 5) == []


def test_mix_handwritten_and_generated(root, monkeypatch):
    write_hand(root, "extraction", [mk("extraction", i, "handwritten") for i in range(3)])
    monkeypatch.setattr(registry, "_generator", lambda a: gen_for(a))
    items = registry.load_area("extraction", 1, 10)
    assert len(items) == 10
    assert [i.source for i in items[:3]] == ["handwritten"] * 3
    assert registry.available_areas() == [
        "extraction",
        *[a for a in registry.AREAS if a != "extraction"],
    ]


def test_more_handwritten_than_n_deterministic(root):
    write_hand(root, "extraction", [mk("extraction", i, "handwritten") for i in range(20)])
    a = registry.load_area("extraction", 7, 5)
    b = registry.load_area("extraction", 7, 5)
    c = registry.load_area("extraction", 8, 5)
    assert len(a) == 5
    assert [i.id for i in a] == [i.id for i in b]
    assert [i.id for i in a] != [i.id for i in c]


def test_n_none_uses_default(root, monkeypatch):
    write_hand(root, "extraction", [mk("extraction", 0, "handwritten")])
    monkeypatch.setattr(registry, "_generator", lambda a: gen_for(a))
    items = registry.load_area("extraction", 1, None)
    assert len(items) == 1 + registry.DEFAULT_N


def test_duplicate_id_and_hash(root):
    write_hand(root, "extraction", [mk("extraction", 1), mk("extraction", 1)])
    with pytest.raises(ValueError, match="Doppelte"):
        registry.load_area("extraction", 1, 5)
    a = mk("extraction", 1)
    b = Item.from_dict({**a.to_dict(), "id": "extraction/t/other"})
    write_hand(root, "extraction", [a, b])
    with pytest.raises(ValueError, match="content_hash"):
        registry.load_area("extraction", 1, 5)


def test_wrong_area_and_generator_collision(root, monkeypatch):
    write_hand(root, "german", [mk("extraction", 1)])
    with pytest.raises(ValueError, match="Bereich"):
        registry.load_area("german", 1, 5)
    write_hand(root, "extraction", [mk("extraction", 1000)])
    monkeypatch.setattr(registry, "_generator", lambda a: gen_for(a))
    with pytest.raises(ValueError, match="Doppelte"):
        registry.load_area("extraction", 1, 5)


def test_unknown_area(root):
    with pytest.raises(ValueError, match="Unbekannter"):
        registry.load_area("nope", 1, 1)


def test_load_suite(root, monkeypatch):
    monkeypatch.setattr(registry, "_generator", lambda a: gen_for(a))
    s = Suite(
        version="1",
        preset="greedy",
        areas=["extraction", "german"],
        repeats=1,
        warmup=0,
        items_per_area=4,
    )
    assert len(registry.load_suite(s)) == 8
    assert len(registry.load_suite(s, areas=["german"])) == 4


def test_real_generator_lookup_absent():
    # ohne Monkeypatch: nicht vorhandenes Modul → None, kein Fehler
    assert registry._generator("long_context") is None or callable(
        registry._generator("long_context")
    )
