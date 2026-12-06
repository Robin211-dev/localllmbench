import copy
import json
from typing import Any

import pytest

from llmbench.scorers.base import ModelOutput, Verdict
from llmbench.tasks.base import Item, check_reference
from llmbench.tasks.gen import tool_calling

SEEDS = [1, 2, 3, 4, 5]
TYPES = {"string", "number", "integer", "boolean", "array", "object"}


def _items() -> list[Item]:
    return [it for s in SEEDS for it in tool_calling.generate(s, 50)]


def _verdict(item: Item, calls: list[dict[str, Any]]) -> Verdict:
    return item.score(ModelOutput(content="", tool_calls=calls)).verdict


def _fn(call: dict[str, Any]) -> dict[str, Any]:
    fn: dict[str, Any] = call["function"]
    return fn


def test_determinism() -> None:
    assert tool_calling.generate(1, 30) == tool_calling.generate(1, 30)
    assert tool_calling.generate(1, 30) != tool_calling.generate(2, 30)


def test_subtypes_balanced() -> None:
    items = tool_calling.generate(1, 50)
    for sub in tool_calling.SUBTYPES:
        assert sum(it.subtype == sub for it in items) == 10


def test_references_correct() -> None:
    for it in _items():
        check_reference(it)
        assert it.reference == ""
        assert it.scorer == "tool_ast"
        assert it.spec["allow_extra_args"] is False
        assert tool_calling.HINT in it.prompt


def test_perturbed_not_correct() -> None:
    for it in _items():
        refs = it.reference_tool_calls
        if not refs:
            extra = [{"function": {"name": it.tools[0]["function"]["name"], "arguments": {}}}]  # type: ignore[index]
            assert _verdict(it, extra) != Verdict.CORRECT, it.id
            continue
        bad = copy.deepcopy(refs)
        _fn(bad[0])["name"] = "falscher_name"
        assert _verdict(it, bad) != Verdict.CORRECT, it.id
        bad = copy.deepcopy(refs)
        args = _fn(bad[0])["arguments"]
        k = next(iter(args))
        v = args[k]
        args[k] = v + 1 if isinstance(v, int | float) else str(v) + " x"
        assert _verdict(it, bad) != Verdict.CORRECT, it.id
        assert _verdict(it, []) != Verdict.CORRECT, it.id
        if it.subtype == "parallel":
            assert len(refs) == 2
            assert _verdict(it, refs[:1]) != Verdict.CORRECT, it.id
            assert _verdict(it, list(reversed(refs))) == Verdict.CORRECT, it.id
        # zusätzliches Argument
        extra_arg = copy.deepcopy(refs)
        _fn(extra_arg[0])["arguments"]["zusatz"] = 1
        assert _verdict(it, extra_arg) != Verdict.CORRECT, it.id


def test_json_string_arguments_still_correct() -> None:
    for it in _items():
        calls = copy.deepcopy(it.reference_tool_calls)
        for c in calls:
            _fn(c)["arguments"] = json.dumps(_fn(c)["arguments"], ensure_ascii=False)
        assert _verdict(it, calls) == Verdict.CORRECT, it.id


def _type_ok(typ: str, enum: list[Any] | None, v: Any) -> bool:
    if enum is not None and v not in enum:
        return False
    if typ == "string":
        return isinstance(v, str)
    if typ == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if typ == "number":
        return isinstance(v, int | float) and not isinstance(v, bool)
    if typ == "boolean":
        return isinstance(v, bool)
    if typ == "array":
        return isinstance(v, list)
    return isinstance(v, dict)


def test_schemas_valid_and_args_match() -> None:
    for it in _items():
        assert it.tools
        by_name = {}
        for t in it.tools:
            assert t["type"] == "function"
            fn = t["function"]
            assert fn["description"]
            params = fn["parameters"]
            assert params["type"] == "object"
            props = params["properties"]
            assert set(params["required"]) <= set(props)
            for p in props.values():
                assert p["type"] in TYPES
            by_name[fn["name"]] = params
        assert len(by_name) == len(it.tools), it.id
        for call in it.reference_tool_calls:
            fn = _fn(call)
            params = by_name[fn["name"]]  # Aufruf nur auf angebotene Tools
            args = fn["arguments"]
            assert set(params["required"]) <= set(args), it.id
            for k, v in args.items():
                p = params["properties"][k]
                assert _type_ok(p["type"], p.get("enum"), v), (it.id, k, v)


def test_tool_counts() -> None:
    for it in _items():
        assert it.tools
        n = len(it.tools)
        if it.subtype == "ein_tool":
            assert n == 1 and len(it.reference_tool_calls) == 1
        elif it.subtype == "auswahl":
            assert 6 <= n <= 10 and len(it.reference_tool_calls) == 1
        elif it.subtype == "parallel":
            assert len(it.reference_tool_calls) == 2
        elif it.subtype == "kein_tool":
            assert it.reference_tool_calls == [] and it.spec["expected"] == []
        else:
            assert len(it.reference_tool_calls) == 1


def test_unique_ids_and_hashes() -> None:
    for s in SEEDS:
        items = tool_calling.generate(s, 50)
        assert len({it.id for it in items}) == 50
        assert len({it.content_hash() for it in items}) == 50


def test_prompt_never_names_tool() -> None:
    for it in _items():
        assert it.tools
        low = it.prompt.lower()
        for t in it.tools:
            assert t["function"]["name"].lower() not in low, it.id


def test_umrechnen_examples() -> None:
    items = [it for it in _items() if it.subtype == "argumente_umrechnen"]
    dated = [it for it in items if it.prompt.startswith("Heute ist")]
    assert dated
    for it in dated:
        assert "Heute ist" in it.prompt and "." in it.prompt.split("der ")[1][:10]
    assert any(_fn(c)["name"] == "set_timer" for it in items for c in it.reference_tool_calls)


@pytest.mark.parametrize("seed", SEEDS)
def test_item_roundtrip(seed: int) -> None:
    for it in tool_calling.generate(seed, 10):
        assert Item.from_dict(it.to_dict()) == it
