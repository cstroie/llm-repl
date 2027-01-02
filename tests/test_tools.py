import datetime

from conftest import FakeResponse

import llm_repl


def test_html_to_text():
    html = """<html><head><title>T</title><style>p{}</style><script>var x=1;</script></head>
    <body><h1>Header</h1><p>Some   <b>bold</b> text &amp; more</p><ul><li>one</li><li>two</li></ul></body></html>"""
    assert llm_repl.html_to_text(html) == "T\nHeader\nSome bold text & more\none\ntwo"


def test_fetch_web_html(make_client):
    page = b"<html><body><p>Hello</p><script>evil()</script></body></html>"
    client = make_client([FakeResponse(headers={"content-type": "text/html"}, content=page)])
    result = client.fetch_web("https://example.com")
    assert result == "Content of https://example.com:\nHello"


def test_fetch_web_truncates(make_client):
    client = make_client([FakeResponse(headers={"content-type": "text/plain"}, content=b"z" * 10000)])
    result = client.fetch_web("http://example.com/a.txt")
    assert "[Content truncated" in result and result.count("z") == llm_repl.FETCH_MAX_CHARS


def test_fetch_web_rejects_binary_and_bad_scheme(make_client):
    client = make_client([FakeResponse(headers={"content-type": "image/png"}, content=b"\x89PNG")])
    assert "not a text document" in client.fetch_web("http://example.com/x.png")
    assert client.fetch_web("file:///etc/passwd").startswith("Error")
    assert client.fetch_web("ftp://x").startswith("Error")


def test_fetch_web_http_error(make_client):
    client = make_client([FakeResponse(status=404, content=b"nope")])
    assert "HTTP 404" in client.fetch_web("http://example.com/missing")


def test_weather_url_is_encoded(make_client):
    client = make_client([FakeResponse(content="Cluj: ☀️ +20°C".encode())])
    result = client.get_weather("Cluj-Napoca, România & co")
    url = client.session.calls[0]["url"]
    assert url == "https://wttr.in/Cluj-Napoca%2C%20Rom%C3%A2nia%20%26%20co?format=3"
    assert result.startswith("Weather for Cluj-Napoca")


def test_weather_validation(make_client):
    client = make_client([FakeResponse(content=b"Unknown location; please try ~45.1,23.2")])
    assert client.get_weather("  ").startswith("Error")
    assert client.get_weather("x" * 101).startswith("Error")
    assert client.get_weather("Nowhere").startswith("Error: no weather data")


def test_date_and_time(make_client):
    client = make_client([])
    assert client.get_date().startswith(datetime.date.today().isoformat())
    assert len(client.get_time().split()[0]) == 8
