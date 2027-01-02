from conftest import FakeResponse, completion


def run(client, text):
    return client.handle_command(text)


def test_exit_and_quit(make_client):
    client = make_client([])
    assert run(client, "/exit").action == "exit"
    assert run(client, "/QUIT").action == "exit"


def test_unknown_and_empty(make_client):
    client = make_client([])
    assert "Unknown command: /foo" in run(client, "/foo").text
    assert "/help" in run(client, "/").text


def test_help_lists_all_commands(make_client):
    client = make_client([])
    text = run(client, "/help").text
    for name in client.command_names():
        assert f"/{name}" in text


def test_model_updates_assistant_name(make_client):
    client = make_client([])
    run(client, "/model qwen3:8b")
    assert client.model == "qwen3:8b" and client.assistant_name == "qwen3"


def test_think(make_client):
    client = make_client([])
    assert "low" in run(client, "/think LOW").text and client.think == "low"
    assert run(client, "/think extreme").text.startswith("Usage")
    assert client.think == "low"


def test_stream_and_tools_toggle(make_client):
    client = make_client([])
    run(client, "/stream on")
    assert client.stream
    assert run(client, "/stream maybe").text.startswith("Usage")
    run(client, "/tools on")
    assert client.tools_enabled and "weather" in run(client, "/tools").text
    run(client, "/tools off")
    assert not client.tools_enabled


def test_tools_on_sends_definitions(make_client):
    client = make_client([FakeResponse(body=completion("ok"))])
    run(client, "/tools on")
    client.chat_completion("hi")
    assert len(client.session.calls[0]["json"]["tools"]) == 4


def test_context(make_client):
    client = make_client([])
    assert "5" in run(client, "/context").text
    run(client, "/context 2")
    assert client.context_size == 2
    assert run(client, "/context 0").text.startswith("Usage")


def test_clear(make_client):
    client = make_client([FakeResponse(body=completion("a"))])
    client.chat_completion("q")
    result = run(client, "/clear")
    assert result.action == "clear" and client.conversation_history == [] and client.transcript == []


def test_retry(make_client):
    client = make_client([FakeResponse(body=completion("a")), FakeResponse(body=completion("b"))])
    assert run(client, "/retry").text == "Nothing to retry."
    client.chat_completion("one")
    client.chat_completion("two")
    result = run(client, "/retry")
    assert result.action == "retry" and result.payload == "two"
    assert [m["content"] for m in client.conversation_history] == ["one", "a"]
    assert [t[2] for t in client.transcript] == ["one", "a"]


def test_save(make_client, tmp_path):
    client = make_client([FakeResponse(body=completion("Hello there"))])
    assert run(client, "/save").text == "Nothing to save yet."
    client.chat_completion("Hi")
    path = tmp_path / "chat.md"
    assert str(path) in run(client, f"/save {path}").text
    text = path.read_text()
    assert "## gemma" in text and "Hello there" in text and "Hi" in text
    assert run(client, f"/save {tmp_path}/missing/x.md").text.startswith("Error")


def test_nick_system_url(make_client):
    client = make_client([])
    run(client, "/nick Costin")
    run(client, "/system Be brief.")
    run(client, "/url http://other/v1/")
    assert client.user_name == "Costin" and client.system_prompt == "Be brief."
    assert client.base_url == "http://other/v1"
