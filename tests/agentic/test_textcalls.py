from llmbench.agentic.textcalls import has_text_tool_call, tool_names

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]
N = tool_names(TOOLS)


def test_tool_names():
    assert {"get_weather"} == N
    assert tool_names(None) == set()
    assert tool_names([{"x": 1}, "y"]) == set()  # type: ignore[list-item]


def test_detects_plain_and_fenced():
    assert has_text_tool_call('{"name": "get_weather", "arguments": {"city": "Köln"}}', N)
    assert has_text_tool_call('```json\n{"name": "get_weather", "parameters": {}}\n```', N)
    assert has_text_tool_call(
        'Text {kaputt} dann {"function": {"name": "get_weather", "arguments": {}}}', N
    )


def test_ignores_other_json_and_prose():
    assert not has_text_tool_call("Das Wetter in Köln ist sonnig.", N)
    assert not has_text_tool_call('{"name": "andere", "arguments": {}}', N)
    assert not has_text_tool_call('{"name": "get_weather"}', N)
    assert not has_text_tool_call("", N)
    assert not has_text_tool_call('{"name": "get_weather", "arguments": {}}', set())
    assert not has_text_tool_call("{ {", N)
