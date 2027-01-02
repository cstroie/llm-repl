"""Shared fixtures: make llm_repl importable and fake HTTP responses."""

import json
import os
import sys
from typing import Any, Dict, List, Optional

import pytest
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm_repl  # noqa: E402


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, status: int = 200, body: Any = None, lines: Optional[List[str]] = None,
                 headers: Optional[Dict[str, str]] = None, content: bytes = b"") -> None:
        self.status_code = status
        self._body = body
        self._lines = lines or []
        self.headers = headers or {}
        self._content = content
        self.encoding = "utf-8"
        self.closed = False

    @property
    def text(self) -> str:
        if self._content:
            return self._content.decode()
        return json.dumps(self._body) if self._body is not None else ""

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("no JSON")
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}", response=self)

    def iter_lines(self, decode_unicode: bool = False):
        yield from self._lines

    def iter_content(self, size: int):
        for i in range(0, len(self._content), size):
            yield self._content[i:i + size]

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeSession:
    """Records requests and replays queued responses."""

    def __init__(self, responses: List[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def _next(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        payload = kwargs.get("json")
        # Snapshot the payload: the client mutates history after sending.
        self.calls.append({"method": method, "url": url, "json": json.loads(json.dumps(payload)), **{
            k: v for k, v in kwargs.items() if k != "json"}})
        if not self.responses:
            raise AssertionError("unexpected request")
        return self.responses.pop(0)

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._next("POST", url, **kwargs)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._next("GET", url, **kwargs)


def sse(*chunks: Dict[str, Any]) -> List[str]:
    """Encode chunks as server-sent event lines."""
    return [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]


def delta(**fields: Any) -> Dict[str, Any]:
    return {"choices": [{"delta": fields}]}


def completion(content: Optional[str] = "", tool_calls: Optional[list] = None, **extra: Any) -> Dict[str, Any]:
    message: Dict[str, Any] = {"role": "assistant", "content": content}
    message.update(extra)
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message}]}


@pytest.fixture
def make_client():
    def factory(responses: List[FakeResponse], **kwargs: Any) -> llm_repl.LLMClient:
        client = llm_repl.LLMClient("http://server/v1/", "gemma3:1b", **kwargs)
        client.session = FakeSession(responses)
        return client
    return factory
