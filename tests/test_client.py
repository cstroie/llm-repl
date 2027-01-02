import json

import pytest

import llm_repl
from conftest import FakeResponse, completion, delta, sse


class Recorder(llm_repl.ChatCallbacks):
    def __init__(self):
        self.content, self.thinking, self.tools = "", "", []

    def on_content(self, text):
        self.content += text

    def on_thinking(self, text):
        self.thinking += text

    def on_tool_call(self, name, args):
        self.tools.append((name, args))


WEATHER_CALL = {"id": "call_1", "type": "function",
                "function": {"name": "weather", "arguments": '{"location": "Bucharest"}'}}


def test_plain_reply(make_client):
    client = make_client([FakeResponse(body=completion("Hi!"))])
    result = client.chat_completion("Hello")
    assert result.content == "Hi!" and result.error is None
    assert [m["role"] for m in client.conversation_history] == ["user", "assistant"]
    payload = client.session.calls[0]["json"]
    assert payload["messages"][0]["role"] == "system"
    assert client.session.calls[0]["url"] == "http://server/v1/chat/completions"


def test_reasoning_effort_only_sent_when_set(make_client):
    client = make_client([FakeResponse(body=completion("a")), FakeResponse(body=completion("b"))])
    client.chat_completion("x")
    assert "reasoning_effort" not in client.session.calls[0]["json"]
    client.think = "none"
    client.chat_completion("y")
    assert client.session.calls[1]["json"]["reasoning_effort"] == "none"


def test_non_stream_tool_round_trip(make_client, monkeypatch):
    client = make_client([
        FakeResponse(body=completion(None, [WEATHER_CALL])),
        FakeResponse(body=completion("It is sunny.")),
    ], tools_enabled=True)
    monkeypatch.setitem(client.tools, "weather", lambda location: f"Sunny in {location}")
    rec = Recorder()
    result = client.chat_completion("Weather?", rec)
    assert result.content == "It is sunny." and result.tool_calls == 1
    assert rec.tools == [("weather", {"location": "Bucharest"})]
    second = client.session.calls[1]["json"]["messages"]
    assistant, tool = second[-2], second[-1]
    assert assistant["role"] == "assistant" and assistant["tool_calls"][0]["id"] == "call_1"
    assert tool == {"role": "tool", "tool_call_id": "call_1", "content": "Sunny in Bucharest"}
    assert client.session.calls[0]["json"]["tools"] == llm_repl.TOOL_DEFINITIONS


def test_streamed_tool_call_split_over_chunks(make_client, monkeypatch):
    first = sse(
        delta(tool_calls=[{"index": 0, "id": "c9", "function": {"name": "weather", "arguments": ""}}]),
        delta(tool_calls=[{"index": 0, "function": {"arguments": '{"locat'}}]),
        delta(tool_calls=[{"index": 0, "function": {"arguments": 'ion": "Iasi"}'}}]),
    )
    second = sse(delta(content="Rain "), delta(content="today."),
                 {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 3}})
    client = make_client([FakeResponse(lines=first), FakeResponse(lines=second)], stream=True, tools_enabled=True)
    monkeypatch.setitem(client.tools, "weather", lambda location: f"rain in {location}")
    rec = Recorder()
    result = client.chat_completion("Weather in Iasi?", rec)
    assert result.content == "Rain today." == rec.content
    assert rec.tools == [("weather", {"location": "Iasi"})]
    assert result.tokens() == (3, False)
    assert client.session.calls[0]["json"]["stream_options"] == {"include_usage": True}
    tool_msg = client.session.calls[1]["json"]["messages"][-1]
    assert tool_msg["tool_call_id"] == "c9" and tool_msg["content"] == "rain in Iasi"


def test_streamed_tool_call_with_dict_arguments(make_client, monkeypatch):
    first = sse(delta(tool_calls=[{"function": {"name": "date", "arguments": {}}}]))
    client = make_client([FakeResponse(lines=first), FakeResponse(lines=sse(delta(content="Today.")))],
                         stream=True, tools_enabled=True)
    result = client.chat_completion("date?")
    assert result.content == "Today."
    call = client.session.calls[1]["json"]["messages"][-2]["tool_calls"][0]
    assert call["function"]["arguments"] == "{}" and call["id"]


def test_reasoning_and_content_are_separated(make_client):
    lines = sse(delta(reasoning="hmm "), delta(reasoning_content="ok"), delta(content="42"))
    client = make_client([FakeResponse(lines=lines)], stream=True)
    rec = Recorder()
    result = client.chat_completion("?", rec)
    assert rec.thinking == "hmm ok" and result.content == "42"
    assert client.conversation_history[-1] == {"role": "assistant", "content": "42"}


def test_sse_without_space_and_error_chunk(make_client):
    ok = ['data:{"choices":[{"delta":{"content":"x"}}]}', "data:[DONE]"]
    bad = ['data: {"error": {"message": "model exploded"}}']
    client = make_client([FakeResponse(lines=ok), FakeResponse(lines=bad)], stream=True)
    assert client.chat_completion("a").content == "x"
    result = client.chat_completion("b")
    assert "model exploded" in result.error


def test_http_error_rolls_back_and_shows_server_message(make_client):
    client = make_client([FakeResponse(status=404, body={"error": {"message": "model 'foo' not found"}})])
    result = client.chat_completion("hello")
    assert "404" in result.error and "model 'foo' not found" in result.error
    assert client.conversation_history == [] and client.transcript == []


def test_rollback_after_trim(make_client):
    client = make_client([FakeResponse(body=completion("a")), FakeResponse(status=500, body={})], context_size=1)
    client.chat_completion("first")
    client.chat_completion("second")
    assert [m["content"] for m in client.conversation_history] == ["first", "a"]
    # Only the last turn is sent with context 1
    assert [m["content"] for m in client.session.calls[1]["json"]["messages"][1:]] == ["second"]


def test_stream_options_fallback(make_client):
    client = make_client([FakeResponse(status=400, body={"error": "unknown field"}),
                          FakeResponse(lines=sse(delta(content="ok")))], stream=True)
    assert client.chat_completion("hi").content == "ok"
    assert "stream_options" not in client.session.calls[1]["json"]


def test_cancel_keeps_partial_answer(make_client):
    def lines():
        yield 'data: {"choices":[{"delta":{"content":"partial"}}]}'
        raise KeyboardInterrupt

    response = FakeResponse()
    response.iter_lines = lambda decode_unicode=False: lines()
    client = make_client([response], stream=True)
    result = client.chat_completion("go")
    assert result.cancelled and result.content == "partial" and response.closed
    assert client.conversation_history[-1]["content"] == "partial"


def test_cancel_without_content_rolls_back(make_client):
    response = FakeResponse()

    def boom(decode_unicode=False):
        raise KeyboardInterrupt
        yield

    response.iter_lines = boom
    client = make_client([response], stream=True)
    assert client.chat_completion("go").cancelled
    assert client.conversation_history == []


def test_tool_loop_limit(make_client):
    responses = [FakeResponse(body=completion("", [WEATHER_CALL]))
                 for _ in range(llm_repl.MAX_TOOL_ITERATIONS + 1)]
    client = make_client(responses, tools_enabled=True)
    client.tools["weather"] = lambda location: "x"
    result = client.chat_completion("loop")
    assert "rounds of tool calls" in result.error and client.conversation_history == []


def test_tool_calls_ignored_when_tools_off(make_client):
    client = make_client([FakeResponse(body=completion("plain", [WEATHER_CALL]))])
    assert client.chat_completion("x").content == "plain"


def test_history_trimmed_by_turns_keeps_tool_messages(make_client):
    client = make_client([], context_size=2)
    h = client.conversation_history
    h += [{"role": "user", "content": "1"}, {"role": "assistant", "content": "a"},
          {"role": "user", "content": "2"}, {"role": "assistant", "content": "", "tool_calls": []},
          {"role": "tool", "tool_call_id": "x", "content": "r"}, {"role": "assistant", "content": "b"}]
    client.add_to_history("user", "3")
    roles = [m["role"] for m in client.conversation_history]
    assert roles == ["user", "assistant", "tool", "assistant", "user"]


@pytest.mark.parametrize("raw,expected", [
    ('{"a": 1}', ({"a": 1}, None)), ({"a": 1}, ({"a": 1}, None)), ("", ({}, None)), (None, ({}, None)),
])
def test_parse_tool_arguments(raw, expected):
    assert llm_repl.parse_tool_arguments(raw) == expected


def test_parse_tool_arguments_errors():
    assert llm_repl.parse_tool_arguments("{bad")[1].startswith("Error")
    assert llm_repl.parse_tool_arguments("[1]")[1].startswith("Error")


def test_run_tool_errors(make_client):
    client = make_client([])
    assert "unknown tool" in client.run_tool("nope", {})
    assert "invalid arguments" in client.run_tool("date", {"x": 1})


def test_list_models(make_client):
    body = {"data": [{"id": "b"}, {"id": "gemma3:1b"}]}
    client = make_client([FakeResponse(body=body), FakeResponse(status=401, body={"error": "bad key"})])
    text = client.list_models()
    assert "* gemma3:1b" in text and "- b" in text
    assert "401" in client.list_models()


def test_non_stream_reasoning_and_usage(make_client):
    body = completion("done", reasoning_content="thought")
    body["usage"] = {"prompt_tokens": 5, "completion_tokens": 7}
    client = make_client([FakeResponse(body=body)])
    rec = Recorder()
    result = client.chat_completion("q", rec)
    assert rec.thinking == "thought" and result.tokens() == (7, False)


def test_null_content_is_stored_as_empty(make_client):
    client = make_client([FakeResponse(body=completion(None))])
    assert client.chat_completion("q").content == ""
    assert client.conversation_history[-1]["content"] == ""


def test_bad_json_response(make_client):
    client = make_client([FakeResponse(body=None)])
    assert client.chat_completion("q").error.startswith("Error")
    assert json.dumps(client.conversation_history) == "[]"
