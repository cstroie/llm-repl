#!/usr/bin/env python3
"""
LLM REPL - Interactive terminal client for Large Language Models

A curses-based REPL for chatting with LLMs through the OpenAI chat-completions
protocol. Works with Ollama (http://localhost:11434/v1), llama.cpp, vLLM, OpenAI
and other compatible servers.

Features:
- IRC-like curses interface with colour-coded speakers and scrollback
- Streaming output, with reasoning ("thinking") shown dimmed
- Tool calling (web fetch, date, time, weather), streamed or not
- Line editor with Unicode input, history, multi-line paste and Tab completion
- Ctrl-C cancels a reply, the layout follows terminal resizes
- Runtime commands (/help lists them), Markdown transcript export
- INI configuration file, environment variable for the API key

Usage:
  python3 llm_repl.py --url http://localhost:11434/v1 --model llama3 --stream
  python3 llm_repl.py            # settings from llm_repl.ini

Copyright (C) 2025 Costin Stroie <costinstroie@eridu.eu.org>

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import argparse
import configparser
import curses
import datetime
import getpass
import html.parser
import json
import locale
import os
import re
import sys
import time
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import requests

VERSION = "2.0.0"
USER_AGENT = f"LLM-REPL/{VERSION}"
DEFAULT_SYSTEM_PROMPT = (
    "You are a concise chat bot. Provide brief, clear responses without unnecessary elaboration."
)
# "default" means: do not send reasoning_effort at all and let the server decide.
THINK_LEVELS = ("default", "none", "minimal", "low", "medium", "high")
DEFAULT_CONTEXT = 5
DEFAULT_TIMEOUT = 300.0
CONNECT_TIMEOUT = 10.0
MAX_TOOL_ITERATIONS = 5
FETCH_MAX_BYTES = 1_000_000
FETCH_MAX_CHARS = 4000
HISTORY_FILE = os.path.join(os.path.expanduser("~"), ".llm_repl_history")
HISTORY_MAX = 500
API_KEY_ENV = "LLM_REPL_API_KEY"
CONFIG_SEARCH_PATHS = (
    "llm_repl.ini",
    os.path.join(os.path.expanduser("~"), ".llm_repl.ini"),
    os.path.join(os.path.expanduser("~"), ".config", "llm_repl.ini"),
)

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "fetch_web",
            "description": "Fetch a web page and return its text content",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "The http(s) URL to fetch"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "date",
            "description": "Get the current local date",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "time",
            "description": "Get the current local time",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get the current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name, optionally with country"}
                },
                "required": ["location"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def char_width(ch: str) -> int:
    """Return the number of terminal cells a character occupies (0, 1 or 2)."""
    if ch.isascii():
        return 1
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def text_width(text: str) -> int:
    """Return the number of terminal cells a string occupies."""
    if text.isascii():
        return len(text)
    return sum(char_width(ch) for ch in text)


def _fit_chars(text: str, width: int) -> int:
    """Return how many leading characters of text fit in width cells."""
    if text.isascii():
        return min(len(text), width)
    used = 0
    for i, ch in enumerate(text):
        used += char_width(ch)
        if used > width:
            return i
    return len(text)


def _wrap_paragraph(line: str, width: int) -> List[str]:
    """Wrap one paragraph (no newlines) at word boundaries."""
    out = []
    while text_width(line) > width:
        fit = max(1, _fit_chars(line, width))
        space = line.rfind(" ", 0, fit + 1)
        if space > 0:
            out.append(line[:space])
            line = line[space + 1:].lstrip(" ")
        else:
            out.append(line[:fit])
            line = line[fit:]
    out.append(line)
    return out


def wrap_text(text: str, width: int) -> List[str]:
    """
    Wrap text to a given cell width, keeping existing line breaks.

    Lines are broken at the last space that fits; words longer than the width
    are split. Always returns at least one (possibly empty) line.
    """
    width = max(1, width)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines: List[str] = []
    for paragraph in text.split("\n"):
        lines.extend(_wrap_paragraph(paragraph.expandtabs(4), width))
    return lines


class _TextExtractor(html.parser.HTMLParser):
    """Collect the visible text of an HTML document."""

    SKIP_TAGS = {"script", "style", "noscript", "template", "svg"}
    BLOCK_TAGS = {
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section",
        "article", "header", "footer", "pre", "blockquote", "table", "ul", "ol", "title",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        elif tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
        elif tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)


def html_to_text(markup: str) -> str:
    """Convert HTML to plain text: drop scripts and styles, collapse whitespace."""
    parser = _TextExtractor()
    try:
        parser.feed(markup)
        parser.close()
    except Exception:  # html.parser is lenient, but never let a bad page kill a tool call
        pass
    lines = (re.sub(r"\s+", " ", line).strip() for line in "".join(parser.parts).split("\n"))
    return "\n".join(line for line in lines if line)


def _server_error_detail(response: requests.Response) -> str:
    """Extract a short error message from an HTTP error response body."""
    try:
        data = response.json()
    except ValueError:
        return (response.text or "").strip()[:300]
    if isinstance(data, dict):
        err = data.get("error", data)
        if isinstance(err, dict):
            err = err.get("message") or err
        return str(err)[:300]
    return str(data)[:300]


def format_request_error(exc: Exception, base_url: str, action: str) -> str:
    """Turn a requests exception into a one-line, user-facing error message."""
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        status = exc.response.status_code
        hints = {
            401: "check your API key",
            403: "access denied",
            404: "check the URL (Ollama needs .../v1) and the model name",
            429: "rate limited, try again later",
        }
        hint = hints.get(status, "server error" if status >= 500 else "")
        message = f"Error: HTTP {status} while {action} at {base_url}"
        if hint:
            message += f" ({hint})"
        detail = _server_error_detail(exc.response)
        return f"{message}: {detail}" if detail else message
    if isinstance(exc, requests.exceptions.Timeout):
        return f"Error: timed out while {action} at {base_url}"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return f"Error: cannot connect to {base_url} while {action} (is the server running and the URL right?)"
    return f"Error while {action}: {exc}"


def parse_on_off(value: str) -> Optional[bool]:
    """Parse on/off style strings; return None if the value is not recognised."""
    value = value.strip().lower()
    if value in ("on", "true", "yes", "1"):
        return True
    if value in ("off", "false", "no", "0"):
        return False
    return None


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------

class ChatCallbacks:
    """Receives events while LLMClient produces a reply. Every method is optional."""

    def on_content(self, text: str) -> None:
        """A piece of the answer arrived."""

    def on_thinking(self, text: str) -> None:
        """A piece of reasoning arrived."""

    def on_status(self, text: str) -> None:
        """The client changed state (waiting, thinking, typing, running a tool)."""

    def on_tool_call(self, name: str, args: Dict[str, Any]) -> None:
        """The model asked to run a tool."""

    def on_tool_result(self, name: str, result: str) -> None:
        """A tool finished."""


@dataclass
class ChatResult:
    """Outcome of one chat_completion call."""

    content: str = ""
    reasoning: str = ""
    error: Optional[str] = None
    cancelled: bool = False
    elapsed: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    estimated_tokens: int = 0
    tool_calls: int = 0

    def tokens(self) -> Tuple[int, bool]:
        """Return (completion token count, whether it is an estimate)."""
        if self.completion_tokens is not None:
            return self.completion_tokens, False
        return self.estimated_tokens, True


@dataclass
class CommandResult:
    """Outcome of a slash command. action is None, 'exit', 'clear' or 'retry'."""

    text: str
    action: Optional[str] = None
    payload: str = ""


@dataclass
class Command:
    """A slash command: handler, argument synopsis and one-line help."""

    handler: Callable[[Optional[str]], CommandResult]
    usage: str
    help: str


class LLMClient:
    """Client for OpenAI-compatible chat-completion APIs, with tool calling."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        system_prompt: str = "",
        context_size: int = DEFAULT_CONTEXT,
        stream: bool = False,
        tools_enabled: bool = False,
        think: str = "default",
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        """
        Set up the client.

        Args:
            base_url: API base URL, e.g. http://localhost:11434/v1
            model: model name
            api_key: bearer token, empty for none
            system_prompt: system prompt, empty for the default one
            context_size: number of conversation turns (user messages) kept
            stream: stream replies token by token
            tools_enabled: offer the built-in tools to the model
            think: reasoning effort, one of THINK_LEVELS ("default" sends nothing)
            timeout: read timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.context_size = max(1, int(context_size))
        self.stream = stream
        self.tools_enabled = tools_enabled
        self.think = think if think in THINK_LEVELS else "default"
        self.timeout = timeout
        try:
            self.user_name = getpass.getuser()
        except Exception:  # getuser raises various errors when no user info is available
            self.user_name = "you"
        self.model = ""
        self.assistant_name = "LLM"
        self.set_model(model)
        self.conversation_history: List[Dict[str, Any]] = []
        self.transcript: List[Tuple[str, str, str]] = []  # (role, name, text), never trimmed
        self.session = requests.Session()
        self._use_stream_options = True
        self.tools: Dict[str, Callable[..., str]] = {
            "fetch_web": self.fetch_web,
            "date": self.get_date,
            "time": self.get_time,
            "weather": self.get_weather,
        }
        self.tool_definitions = TOOL_DEFINITIONS
        self.commands = self._build_commands()

    # -- state -------------------------------------------------------------

    def set_model(self, model: str) -> None:
        """Change the model and derive the assistant display name from it."""
        self.model = model
        self.assistant_name = re.sub(r"[^a-zA-Z0-9].*$", "", model) or "LLM"

    def add_to_history(self, role: str, content: str) -> None:
        """Append a plain message to the conversation history and trim it."""
        self._append({"role": role, "content": content})
        self._trim_history()

    def _append(self, message: Dict[str, Any]) -> None:
        # No trimming here: a failed turn is rolled back and must not cost older turns.
        self.conversation_history.append(message)

    def _window(self) -> List[Dict[str, Any]]:
        """Return the last context_size turns; a turn starts at a user message."""
        starts = [i for i, m in enumerate(self.conversation_history) if m["role"] == "user"]
        if len(starts) > self.context_size:
            return self.conversation_history[starts[-self.context_size]:]
        return self.conversation_history

    def _trim_history(self) -> None:
        self.conversation_history = list(self._window())

    def get_messages(self) -> List[Dict[str, Any]]:
        """Return the messages to send: system prompt plus the last context_size turns."""
        messages: List[Dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self._window())
        return messages

    def clear(self) -> None:
        """Forget the conversation."""
        self.conversation_history.clear()
        self.transcript.clear()

    # -- HTTP --------------------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(self) -> Dict[str, Any]:
        """Build the request body from the current history (rebuilt for every request)."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": self.get_messages(),
            "stream": self.stream,
        }
        if self.stream and self._use_stream_options:
            payload["stream_options"] = {"include_usage": True}
        if self.think != "default":
            payload["reasoning_effort"] = self.think
        if self.tools_enabled:
            payload["tools"] = self.tool_definitions
            payload["tool_choice"] = "auto"
        return payload

    def _post(self, payload: Dict[str, Any]) -> requests.Response:
        url = f"{self.base_url}/chat/completions"
        kwargs = {"headers": self._headers(), "stream": self.stream, "timeout": (CONNECT_TIMEOUT, self.timeout)}
        response = self.session.post(url, json=payload, **kwargs)
        if response.status_code == 400 and "stream_options" in payload:
            # Older servers reject stream_options; retry once without it and remember.
            response.close()
            self._use_stream_options = False
            payload.pop("stream_options")
            response = self.session.post(url, json=payload, **kwargs)
        response.raise_for_status()
        return response

    # -- chat --------------------------------------------------------------

    def chat_completion(self, user_input: str, callbacks: Optional[ChatCallbacks] = None) -> ChatResult:
        """
        Send a user message and run the reply loop, including tool calls.

        Progress is reported through callbacks. On error the turn is removed from
        history so the conversation stays consistent; on Ctrl-C (KeyboardInterrupt)
        any partial answer is kept.
        """
        cb = callbacks or ChatCallbacks()
        result = ChatResult()
        user_message = {"role": "user", "content": user_input}
        self._append(user_message)
        self.transcript.append(("user", self.user_name, user_input))
        start = time.monotonic()
        try:
            self._reply_loop(cb, result)
        except KeyboardInterrupt:
            result.cancelled = True
        except requests.exceptions.RequestException as e:
            result.error = format_request_error(e, self.base_url, "requesting a chat completion")
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            result.error = f"Error: unexpected response from {self.base_url}: {e}"
        result.elapsed = time.monotonic() - start
        self._finish_turn(result, user_message)
        return result

    def _reply_loop(self, cb: ChatCallbacks, result: ChatResult) -> None:
        for _ in range(MAX_TOOL_ITERATIONS + 1):
            cb.on_status(f"{self.assistant_name} is waiting...")
            message = self._request(cb, result)
            tool_calls = message.get("tool_calls") if self.tools_enabled else None
            if not tool_calls:
                result.content = message.get("content") or ""
                return
            self._execute_tool_calls(message, cb)
            result.tool_calls += len(tool_calls)
        result.error = (
            f"Error: stopped after {MAX_TOOL_ITERATIONS} rounds of tool calls; "
            "the model may be stuck in a loop. Try rephrasing."
        )

    def _finish_turn(self, result: ChatResult, user_message: Dict[str, Any]) -> None:
        keep_partial = result.cancelled and result.content and not result.error
        if result.error or (result.cancelled and not keep_partial):
            # Find the turn by identity: trimming may have shifted indexes.
            for i, message in enumerate(self.conversation_history):
                if message is user_message:
                    del self.conversation_history[i:]
                    break
            self.transcript.pop()
            return
        self._append({"role": "assistant", "content": result.content})
        self._trim_history()
        self.transcript.append(("assistant", self.assistant_name, result.content))

    def _request(self, cb: ChatCallbacks, result: ChatResult) -> Dict[str, Any]:
        """Make one request; return the assistant message (content, tool_calls)."""
        result.content = ""
        response = self._post(self._build_payload())
        try:
            if self.stream:
                return self._parse_stream(response, cb, result)
            return self._parse_response(response, cb, result)
        finally:
            response.close()

    @staticmethod
    def _apply_usage(usage: Any, result: ChatResult) -> None:
        if not isinstance(usage, dict):
            return
        if isinstance(usage.get("prompt_tokens"), int):
            result.prompt_tokens = usage["prompt_tokens"]
        if isinstance(usage.get("completion_tokens"), int):
            result.completion_tokens = (result.completion_tokens or 0) + usage["completion_tokens"]

    def _parse_response(self, response: requests.Response, cb: ChatCallbacks, result: ChatResult) -> Dict[str, Any]:
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("response is not a JSON object")
        if data.get("error") and not data.get("choices"):
            raise ValueError(str(data["error"]))
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("response has no 'choices'")
        message = choices[0].get("message") or {}
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        if reasoning:
            result.reasoning += reasoning
            cb.on_thinking(reasoning)
        content = message.get("content") or ""
        if content:
            result.content = content
            result.estimated_tokens += max(1, len(content) // 4)
            cb.on_content(content)
        self._apply_usage(data.get("usage"), result)
        return {"content": content, "tool_calls": message.get("tool_calls") or []}

    def _parse_stream(self, response: requests.Response, cb: ChatCallbacks, result: ChatResult) -> Dict[str, Any]:
        tool_calls: Dict[int, Dict[str, Any]] = {}
        state = ""
        usage = None
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if chunk.get("error"):
                raise ValueError(str(chunk["error"]))
            usage = chunk.get("usage") or usage
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            state = self._handle_delta(delta, state, cb, result)
            for call in delta.get("tool_calls") or []:
                _merge_tool_call_delta(tool_calls, call)
        self._apply_usage(usage, result)
        return {"content": result.content, "tool_calls": [tool_calls[k] for k in sorted(tool_calls)]}

    def _handle_delta(self, delta: Dict[str, Any], state: str, cb: ChatCallbacks, result: ChatResult) -> str:
        """Dispatch reasoning and content pieces of a stream delta; return the new state."""
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            if state != "thinking":
                cb.on_status(f"{self.assistant_name} is thinking...")
            result.reasoning += reasoning
            cb.on_thinking(reasoning)
            state = "thinking"
        content = delta.get("content")
        if content:
            if state != "typing":
                cb.on_status(f"{self.assistant_name} is typing...")
            result.content += content
            result.estimated_tokens += 1
            cb.on_content(content)
            state = "typing"
        return state

    # -- tools -------------------------------------------------------------

    def _execute_tool_calls(self, message: Dict[str, Any], cb: ChatCallbacks) -> None:
        """Record the assistant's tool calls, run them and record the results."""
        calls = []
        for i, call in enumerate(message["tool_calls"]):
            fn = call.get("function") or {}
            raw_args = fn.get("arguments")
            calls.append({
                "id": call.get("id") or f"call_{len(self.conversation_history)}_{i}",
                "type": "function",
                "function": {
                    "name": fn.get("name") or "unknown",
                    "arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {}),
                },
            })
        self._append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            args, error = parse_tool_arguments(call["function"]["arguments"])
            cb.on_tool_call(name, args or {})
            cb.on_status(f"Running tool {name}...")
            output = error or self.run_tool(name, args or {})
            cb.on_tool_result(name, output)
            self._append({"role": "tool", "tool_call_id": call["id"], "content": output})

    def run_tool(self, name: str, args: Dict[str, Any]) -> str:
        """Run a tool by name; errors are returned as text for the model to read."""
        if name not in self.tools:
            return f"Error: unknown tool '{name}'. Available tools: {', '.join(self.tools)}"
        try:
            return str(self.tools[name](**args))
        except TypeError as e:
            return f"Error: invalid arguments for tool '{name}': {e}"
        except Exception as e:  # a failing tool must not end the conversation
            return f"Error: tool '{name}' failed: {e}"

    def fetch_web(self, url: str) -> str:
        """Fetch a web page and return its text (HTML is converted to plain text)."""
        url = url.strip()
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return f"Error: only http(s) URLs can be fetched, got: {url}"
        try:
            with self.session.get(url, timeout=(CONNECT_TIMEOUT, 20),
                                  headers={"User-Agent": USER_AGENT}, stream=True) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").lower()
                if content_type and not any(t in content_type for t in ("text/", "html", "xml", "json")):
                    return f"Error: {url} is not a text document (Content-Type: {content_type})"
                raw, truncated = _read_limited(response, FETCH_MAX_BYTES)
                encoding = response.encoding if "charset" in content_type else "utf-8"
        except requests.exceptions.RequestException as e:
            return format_request_error(e, url, "fetching the page")
        try:
            text = raw.decode(encoding or "utf-8", errors="replace")
        except LookupError:
            text = raw.decode("utf-8", errors="replace")
        if "html" in content_type or text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
            text = html_to_text(text)
        if len(text) > FETCH_MAX_CHARS:
            text, truncated = text[:FETCH_MAX_CHARS], True
        note = f"\n\n[Content truncated at {FETCH_MAX_CHARS} characters]" if truncated else ""
        return f"Content of {url}:\n{text}{note}"

    def get_date(self) -> str:
        """Return the current local date as YYYY-MM-DD (weekday)."""
        return datetime.datetime.now().strftime("%Y-%m-%d (%A)")

    def get_time(self) -> str:
        """Return the current local time as HH:MM:SS with the timezone."""
        return datetime.datetime.now().astimezone().strftime("%H:%M:%S %Z")

    def get_weather(self, location: str) -> str:
        """Return a one-line weather report for a location, from wttr.in."""
        location = (location or "").strip()
        if not location:
            return "Error: location cannot be empty."
        if len(location) > 100:
            return f"Error: location name too long ({len(location)} characters, maximum 100)."
        url = f"https://wttr.in/{urllib.parse.quote(location, safe='')}?format=3"
        try:
            response = self.session.get(url, timeout=(CONNECT_TIMEOUT, 15), headers={"User-Agent": USER_AGENT})
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            return format_request_error(e, "wttr.in", f"getting the weather for '{location}'")
        report = response.text.strip()
        if not report or report.lower().startswith(("error", "unknown location")):
            return f"Error: no weather data for '{location}'. Try a more specific name (city, country)."
        return f"Weather for {location}: {report}"

    # -- models ------------------------------------------------------------

    def list_models(self) -> str:
        """Return the list of models the server offers, or an error message."""
        try:
            response = self.session.get(f"{self.base_url}/models", headers=self._headers(),
                                        timeout=(CONNECT_TIMEOUT, 15))
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as e:
            return format_request_error(e, self.base_url, "listing models")
        except ValueError:
            return f"Error: {self.base_url}/models did not return JSON."
        entries = data.get("data") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            return f"Error: unexpected /models response from {self.base_url}."
        models = sorted(m["id"] for m in entries if isinstance(m, dict) and "id" in m)
        if not models:
            return f"No models listed at {self.base_url}."
        lines = [f"  {'*' if m == self.model else '-'} {m}" for m in models]
        return "Available models (* = current):\n" + "\n".join(lines)

    # -- commands ----------------------------------------------------------

    def _build_commands(self) -> Dict[str, Command]:
        exit_cmd = Command(lambda _arg: CommandResult("Goodbye!", "exit"), "", "Exit the application")
        return {
            "clear": Command(self._cmd_clear, "", "Clear the conversation and the screen"),
            "context": Command(self._cmd_context, "[N]", "Show or set the number of turns kept"),
            "exit": exit_cmd,
            "help": Command(lambda _arg: CommandResult(self.show_help()), "", "Show this help"),
            "model": Command(self._cmd_model, "[NAME]", "Show or change the model"),
            "models": Command(lambda _arg: CommandResult(self.list_models()), "", "List available models"),
            "nick": Command(self._cmd_nick, "[NAME]", "Show or change your nickname"),
            "quit": exit_cmd,
            "retry": Command(self._cmd_retry, "", "Regenerate the last answer"),
            "save": Command(self._cmd_save, "[FILE]", "Save the conversation as Markdown"),
            "stream": Command(self._cmd_stream, "[on|off]", "Show or toggle streaming"),
            "system": Command(self._cmd_system, "[PROMPT]", "Show or change the system prompt"),
            "think": Command(self._cmd_think, "[LEVEL]", "Show or set reasoning: " + "|".join(THINK_LEVELS)),
            "tools": Command(self._cmd_tools, "[on|off]", "Show or toggle tools"),
            "url": Command(self._cmd_url, "[URL]", "Show or change the API URL"),
        }

    def command_names(self) -> List[str]:
        """Return the sorted command names (without the slash)."""
        return sorted(self.commands)

    def handle_command(self, command: str) -> CommandResult:
        """Run a slash command such as '/model llama3'."""
        parts = command[1:].strip().split(maxsplit=1)
        if not parts:
            return CommandResult("Type /help for the list of commands.")
        name = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else None
        entry = self.commands.get(name)
        if entry is None:
            return CommandResult(f"Unknown command: /{name}. Type /help for the list of commands.")
        return entry.handler(arg)

    def show_help(self) -> str:
        """Return the help text listing commands and keys."""
        rows = [(f"/{name} {cmd.usage}".rstrip(), cmd.help) for name, cmd in sorted(self.commands.items())]
        pad = max(len(r[0]) for r in rows) + 2
        lines = ["Commands:"] + [f"  {syn.ljust(pad)}{text}" for syn, text in rows]
        lines += [
            "Keys:",
            "  Enter send | Ctrl-J newline | Up/Down input history | Tab complete command",
            "  PgUp/PgDn scroll | Ctrl-A/E start/end | Ctrl-U/K/W delete | Ctrl-C cancel | Ctrl-D quit",
        ]
        return "\n".join(lines)

    def _cmd_clear(self, _arg: Optional[str]) -> CommandResult:
        self.clear()
        return CommandResult("Conversation cleared.", "clear")

    def _cmd_context(self, arg: Optional[str]) -> CommandResult:
        if arg is None:
            return CommandResult(f"Context size: {self.context_size} turns")
        if not arg.isdigit() or int(arg) < 1:
            return CommandResult("Usage: /context N (a positive number of turns)")
        self.context_size = int(arg)
        self._trim_history()
        return CommandResult(f"Context size set to {self.context_size} turns")

    def _cmd_model(self, arg: Optional[str]) -> CommandResult:
        if arg:
            self.set_model(arg)
            return CommandResult(f"Model changed to: {self.model}")
        return CommandResult(f"Current model: {self.model}")

    def _cmd_nick(self, arg: Optional[str]) -> CommandResult:
        if arg:
            self.user_name = arg
            return CommandResult(f"Nickname changed to: {self.user_name}")
        return CommandResult(f"Current nickname: {self.user_name}")

    def _cmd_retry(self, _arg: Optional[str]) -> CommandResult:
        starts = [i for i, m in enumerate(self.conversation_history) if m["role"] == "user"]
        if not starts:
            return CommandResult("Nothing to retry.")
        user_text = self.conversation_history[starts[-1]]["content"]
        del self.conversation_history[starts[-1]:]
        while self.transcript and self.transcript[-1][0] != "user":
            self.transcript.pop()
        if self.transcript:
            self.transcript.pop()
        return CommandResult("Retrying the last message...", "retry", user_text)

    def _cmd_save(self, arg: Optional[str]) -> CommandResult:
        if not self.transcript:
            return CommandResult("Nothing to save yet.")
        path = os.path.expanduser(arg) if arg else datetime.datetime.now().strftime("llm_repl-%Y%m%d-%H%M%S.md")
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.transcript_markdown())
        except OSError as e:
            return CommandResult(f"Error: cannot save to {path}: {e.strerror}")
        return CommandResult(f"Conversation saved to {os.path.abspath(path)}")

    def transcript_markdown(self) -> str:
        """Return the full conversation as a Markdown document."""
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        out = [
            "# LLM REPL conversation", "",
            f"- Date: {now}", f"- Model: {self.model}", f"- Server: {self.base_url}", "",
            f"> System: {self.system_prompt}", "",
        ]
        for _role, name, text in self.transcript:
            out += [f"## {name}", "", text, ""]
        return "\n".join(out)

    def _cmd_stream(self, arg: Optional[str]) -> CommandResult:
        if arg is None:
            return CommandResult(f"Streaming is {'ON' if self.stream else 'OFF'}")
        value = parse_on_off(arg)
        if value is None:
            return CommandResult("Usage: /stream on|off")
        self.stream = value
        return CommandResult(f"Streaming {'enabled' if value else 'disabled'}")

    def _cmd_system(self, arg: Optional[str]) -> CommandResult:
        if arg:
            self.system_prompt = arg
            return CommandResult(f"System prompt changed to: {self.system_prompt}")
        return CommandResult(f"Current system prompt: {self.system_prompt}")

    def _cmd_think(self, arg: Optional[str]) -> CommandResult:
        if arg is None:
            return CommandResult(f"Current think level: {self.think}")
        if arg.lower() not in THINK_LEVELS:
            return CommandResult(f"Usage: /think {'|'.join(THINK_LEVELS)} (got '{arg}')")
        self.think = arg.lower()
        return CommandResult(f"Think level set to: {self.think}")

    def _cmd_tools(self, arg: Optional[str]) -> CommandResult:
        if arg is None:
            if self.tools_enabled:
                return CommandResult(f"Tools are ON. Available tools: {', '.join(self.tools)}")
            return CommandResult("Tools are OFF")
        value = parse_on_off(arg)
        if value is None:
            return CommandResult("Usage: /tools on|off")
        self.tools_enabled = value
        return CommandResult(f"Tools {'enabled' if value else 'disabled'}")

    def _cmd_url(self, arg: Optional[str]) -> CommandResult:
        if arg:
            self.base_url = arg.rstrip("/")
            self._use_stream_options = True
            return CommandResult(f"URL changed to: {self.base_url}")
        return CommandResult(f"Current URL: {self.base_url}")


def parse_tool_arguments(raw: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse tool-call arguments (a JSON string or a dict); return (args, error)."""
    if isinstance(raw, dict):
        return raw, None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, None
    try:
        args = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as e:
        return None, f"Error: tool arguments are not valid JSON: {e}"
    if not isinstance(args, dict):
        return None, "Error: tool arguments must be a JSON object"
    return args, None


def _merge_tool_call_delta(calls: Dict[int, Dict[str, Any]], delta: Dict[str, Any]) -> None:
    """Merge one streamed tool-call fragment into the calls collected so far."""
    index = delta.get("index")
    if not isinstance(index, int):
        index = len(calls)
    slot = calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
    if delta.get("id"):
        slot["id"] = delta["id"]
    fn = delta.get("function") or {}
    if fn.get("name") and not slot["function"]["name"]:
        slot["function"]["name"] = fn["name"]
    args = fn.get("arguments")
    if isinstance(args, dict):
        slot["function"]["arguments"] = json.dumps(args)
    elif isinstance(args, str):
        slot["function"]["arguments"] += args


def _read_limited(response: requests.Response, limit: int) -> Tuple[bytes, bool]:
    """Read at most limit bytes of a streamed response; return (data, truncated)."""
    data = bytearray()
    for chunk in response.iter_content(65536):
        data.extend(chunk)
        if len(data) >= limit:
            return bytes(data[:limit]), True
    return bytes(data), False


# ---------------------------------------------------------------------------
# Line editor (pure logic, no curses calls, so it can be unit tested)
# ---------------------------------------------------------------------------

Key = Union[str, int]


class LineEditor:
    """Single-line input buffer with cursor, history and command completion."""

    def __init__(self, history: Optional[List[str]] = None, completions: Optional[List[str]] = None) -> None:
        self.text = ""
        self.pos = 0
        self.offset = 0
        self.history: List[str] = list(history or [])
        self.hist_index = len(self.history)
        self.draft = ""
        self.completions = completions or []
        self.matches: List[str] = []

    def clear(self) -> None:
        """Empty the buffer."""
        self.text, self.pos, self.offset = "", 0, 0

    def insert(self, s: str) -> None:
        """Insert text at the cursor."""
        self.text = self.text[:self.pos] + s + self.text[self.pos:]
        self.pos += len(s)

    def backspace(self) -> None:
        """Delete the character before the cursor."""
        if self.pos > 0:
            self.text = self.text[:self.pos - 1] + self.text[self.pos:]
            self.pos -= 1

    def delete(self) -> None:
        """Delete the character under the cursor."""
        self.text = self.text[:self.pos] + self.text[self.pos + 1:]

    def delete_word(self) -> None:
        """Delete the word before the cursor (Ctrl-W)."""
        start = len(self.text[:self.pos].rstrip())
        start = self.text.rfind(" ", 0, start) + 1
        self.text = self.text[:start] + self.text[self.pos:]
        self.pos = start

    def kill_before(self) -> None:
        """Delete from line start to the cursor (Ctrl-U)."""
        self.text = self.text[self.pos:]
        self.pos = 0

    def kill_after(self) -> None:
        """Delete from the cursor to the end (Ctrl-K)."""
        self.text = self.text[:self.pos]

    def history_prev(self) -> None:
        """Recall the previous history entry."""
        if self.hist_index == 0:
            return
        if self.hist_index == len(self.history):
            self.draft = self.text
        self.hist_index -= 1
        self.text = self.history[self.hist_index]
        self.pos = len(self.text)

    def history_next(self) -> None:
        """Recall the next history entry, or the unsent draft."""
        if self.hist_index >= len(self.history):
            return
        self.hist_index += 1
        self.text = self.draft if self.hist_index == len(self.history) else self.history[self.hist_index]
        self.pos = len(self.text)

    def complete(self) -> List[str]:
        """Complete a /command; return the candidates (more than one means ambiguous)."""
        if not self.text.startswith("/") or " " in self.text:
            self.matches = []
            return self.matches
        self.matches = [c for c in self.completions if c.startswith(self.text)]
        if len(self.matches) == 1:
            self.text = self.matches[0] + " "
        elif self.matches:
            self.text = os.path.commonprefix(self.matches)
        self.pos = len(self.text)
        return self.matches

    def submit(self) -> str:
        """Return the buffer, record it in history and clear it."""
        text = self.text
        if text.strip() and (not self.history or self.history[-1] != text):
            self.history.append(text)
            del self.history[:-HISTORY_MAX]
        self.hist_index = len(self.history)
        self.draft = ""
        self.clear()
        return text

    def handle_key(self, key: Key) -> Optional[str]:
        """
        Apply a key. Returns None when handled, or an action for the caller:
        'submit', 'eof', 'interrupt', 'complete' or 'unhandled'.
        """
        if isinstance(key, str):
            return self._handle_char(key)
        actions: Dict[int, Callable[[], None]] = {
            curses.KEY_LEFT: lambda: setattr(self, "pos", max(0, self.pos - 1)),
            curses.KEY_RIGHT: lambda: setattr(self, "pos", min(len(self.text), self.pos + 1)),
            curses.KEY_HOME: lambda: setattr(self, "pos", 0),
            curses.KEY_END: lambda: setattr(self, "pos", len(self.text)),
            curses.KEY_BACKSPACE: self.backspace,
            curses.KEY_DC: self.delete,
            curses.KEY_UP: self.history_prev,
            curses.KEY_DOWN: self.history_next,
        }
        if key == curses.KEY_ENTER:
            return "submit"
        if key in actions:
            actions[key]()
            return None
        return "unhandled"

    def _handle_char(self, ch: str) -> Optional[str]:
        controls: Dict[str, Callable[[], None]] = {
            "\x7f": self.backspace, "\b": self.backspace,
            "\x01": lambda: setattr(self, "pos", 0),
            "\x05": lambda: setattr(self, "pos", len(self.text)),
            "\x02": lambda: setattr(self, "pos", max(0, self.pos - 1)),
            "\x06": lambda: setattr(self, "pos", min(len(self.text), self.pos + 1)),
            "\x15": self.kill_before, "\x0b": self.kill_after, "\x17": self.delete_word,
            "\n": lambda: self.insert("\n"),
        }
        if ch == "\r":
            return "submit"
        if ch == "\x03":
            return "interrupt"
        if ch == "\x04":
            if not self.text:
                return "eof"
            self.delete()
            return None
        if ch == "\t":
            self.complete()
            return "complete"
        if ch in controls:
            controls[ch]()
            return None
        if ch.isprintable():
            self.insert(ch)
        return None

    def view(self, width: int) -> Tuple[str, int]:
        """Return (visible text, cursor column) for a field width cells wide."""
        if width <= 0:
            return "", 0
        shown = self.text.replace("\n", "\u21b5")
        self.offset = min(self.offset, self.pos)
        while self.offset < self.pos and text_width(shown[self.offset:self.pos]) >= width:
            self.offset += 1
        tail = shown[self.offset:]
        return tail[:_fit_chars(tail, width)], text_width(shown[self.offset:self.pos])


def load_history(path: str) -> List[str]:
    """Load input history (one JSON string per line); missing or bad files give []."""
    try:
        with open(path, encoding="utf-8") as f:
            entries = []
            for line in f:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, str):
                    entries.append(value)
            return entries[-HISTORY_MAX:]
    except OSError:
        return []


def save_history(path: str, entries: List[str]) -> None:
    """Save input history, readable only by the user since prompts can be private."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for entry in entries[-HISTORY_MAX:]:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


# Sequences some terminals send that curses may not translate (wrong TERM, no keypad mode).
ESCAPE_KEYS: Dict[str, int] = {
    "[A": curses.KEY_UP, "[B": curses.KEY_DOWN, "[C": curses.KEY_RIGHT, "[D": curses.KEY_LEFT,
    "OA": curses.KEY_UP, "OB": curses.KEY_DOWN, "OC": curses.KEY_RIGHT, "OD": curses.KEY_LEFT,
    "[H": curses.KEY_HOME, "[F": curses.KEY_END, "OH": curses.KEY_HOME, "OF": curses.KEY_END,
    "[1~": curses.KEY_HOME, "[4~": curses.KEY_END, "[3~": curses.KEY_DC,
    "[5~": curses.KEY_PPAGE, "[6~": curses.KEY_NPAGE,
}


def _read_escape_sequence(read: Callable[[], Key]) -> str:
    """
    Read the rest of an escape sequence after ESC with a non-blocking reader.

    Stops at the final byte of a CSI/SS3 sequence so that keys typed right after
    are not swallowed. Returns "" for a lone Escape.
    """
    seq = ""
    try:
        first = read()
        if not isinstance(first, str):
            return ""
        seq = first
        if first not in ("[", "O"):
            return seq  # Alt+key
        while len(seq) < 16:
            ch = read()
            if not isinstance(ch, str):
                break
            seq += ch
            if "\x40" <= ch <= "\x7e" and not (first == "[" and ch == "[" and len(seq) == 2):
                break
    except curses.error:
        pass
    return seq


# ---------------------------------------------------------------------------
# Curses user interface
# ---------------------------------------------------------------------------

@dataclass
class Message:
    """One block on screen. role: user, assistant, thinking, tool or system."""

    role: str
    name: str
    text: str = ""
    _key: Tuple[int, int] = field(default=(-1, -1), repr=False, compare=False)
    _lines: List[Tuple[str, str]] = field(default_factory=list, repr=False, compare=False)

    @property
    def prefix(self) -> str:
        """Label drawn before the first line."""
        if self.role == "thinking":
            return "(think) "
        if self.role == "tool":
            return "  "
        return f"{self.name}: "

    def wrapped(self, width: int) -> List[Tuple[str, str]]:
        """Return (prefix or indent, body) rows; cached until the text or width changes."""
        key = (len(self.text), width)
        if key != self._key:
            prefix = self.prefix
            indent = " " * text_width(prefix)
            body = wrap_text(self.text, width - text_width(prefix))
            self._lines = [(prefix if i == 0 else indent, line) for i, line in enumerate(body)]
            self._key = key
        return self._lines


COLOR_USER, COLOR_ASSISTANT, COLOR_SYSTEM, COLOR_BAR, COLOR_DIM = 1, 2, 3, 4, 5
RENDER_INTERVAL = 1 / 30


class ChatUI(ChatCallbacks):
    """IRC-like curses front end: title bar, scrollback, status bar, input line."""

    def __init__(self, stdscr: "curses.window", client: LLMClient, history_path: str = HISTORY_FILE) -> None:
        self.stdscr = stdscr
        self.client = client
        self.history_path = history_path
        self.messages: List[Message] = []
        self.scroll = 0  # rows scrolled up from the bottom
        self.status_text = ""
        self.last_result: Optional[ChatResult] = None
        self.current: Optional[Message] = None
        self.pasting = False
        self.last_render = 0.0
        self.editor = LineEditor(load_history(history_path), ["/" + c for c in client.command_names()])
        self._init_colors()
        self.layout()

    # -- setup -------------------------------------------------------------

    def _init_colors(self) -> None:
        self.has_colors = False
        try:
            curses.start_color()
            try:
                curses.use_default_colors()
                background = -1
            except curses.error:
                background = curses.COLOR_BLACK
            curses.init_pair(COLOR_USER, curses.COLOR_GREEN, background)
            curses.init_pair(COLOR_ASSISTANT, curses.COLOR_CYAN, background)
            curses.init_pair(COLOR_SYSTEM, curses.COLOR_YELLOW, background)
            curses.init_pair(COLOR_BAR, curses.COLOR_WHITE, curses.COLOR_BLUE)
            curses.init_pair(COLOR_DIM, curses.COLOR_WHITE, background)
            self.has_colors = curses.has_colors()
        except curses.error:
            pass

    def _color(self, pair: int) -> int:
        return curses.color_pair(pair) if self.has_colors else 0

    def _attr(self, role: str) -> int:
        if role == "user":
            return self._color(COLOR_USER)
        if role == "assistant":
            return self._color(COLOR_ASSISTANT)
        if role in ("thinking", "tool"):
            return self._color(COLOR_DIM if role == "thinking" else COLOR_SYSTEM) | curses.A_DIM
        return self._color(COLOR_SYSTEM)

    def layout(self) -> None:
        """(Re)create the windows for the current terminal size."""
        self.height, self.width = self.stdscr.getmaxyx()
        self.out_h = max(1, self.height - 3)
        try:
            self.title_win = curses.newwin(1, self.width, 0, 0)
            self.output_win = curses.newwin(self.out_h, self.width, 1, 0)
            self.status_win = curses.newwin(1, self.width, min(self.height - 2, self.out_h + 1), 0)
            self.input_win = curses.newwin(1, self.width, min(self.height - 1, self.out_h + 2), 0)
        except curses.error:
            return  # terminal too small; keep the previous windows
        self.input_win.keypad(True)
        self.stdscr.erase()
        self.stdscr.noutrefresh()

    # -- drawing -----------------------------------------------------------

    @staticmethod
    def _put(win: "curses.window", y: int, x: int, text: str, attr: int = 0) -> None:
        _, width = win.getmaxyx()
        room = width - x
        if room <= 0:
            return
        try:
            win.addstr(y, x, text[:_fit_chars(text, room)], attr)
        except curses.error:
            pass  # writing the bottom-right cell raises after drawing; harmless

    def _bar(self, win: "curses.window", left: str, right: str = "") -> None:
        win.erase()
        gap = self.width - text_width(left) - text_width(right)
        line = left + " " * gap + right if gap > 0 else left
        self._put(win, 0, 0, line.ljust(self.width), self._color(COLOR_BAR))
        win.noutrefresh()

    def draw_title(self) -> None:
        """Draw the title bar."""
        self._bar(self.title_win, f" LLM REPL - {self.client.assistant_name} ({self.client.model})",
                  f"{self.client.base_url} ")

    def draw_status(self) -> None:
        """Draw the status bar: transient status, or settings and last reply stats."""
        if self.status_text:
            self._bar(self.status_win, f" {self.status_text}")
            return
        c = self.client
        parts = [c.user_name, f"Stream: {'ON' if c.stream else 'OFF'}",
                 f"Tools: {'ON' if c.tools_enabled else 'OFF'}", f"Ctx: {c.context_size}"]
        if c.think != "default":
            parts.append(f"Think: {c.think}")
        right = f"[scrolled {self.scroll}] " if self.scroll else self._stats_text()
        self._bar(self.status_win, " " + " | ".join(parts), right)

    def _stats_text(self) -> str:
        r = self.last_result
        if not r or r.error or r.elapsed <= 0:
            return ""
        tokens, estimated = r.tokens()
        if not tokens:
            return f"{r.elapsed:.1f}s "
        approx = "~" if estimated else ""
        return f"{r.elapsed:.1f}s, {approx}{tokens} tok, {approx}{tokens / r.elapsed:.1f} tok/s "

    def _visible_rows(self) -> List[Tuple[str, str, int]]:
        width = max(2, self.width - 1)
        total = sum(len(m.wrapped(width)) for m in self.messages)
        self.scroll = max(0, min(self.scroll, total - self.out_h))
        need = self.out_h + self.scroll
        rows: List[Tuple[str, str, int]] = []
        for msg in reversed(self.messages):
            attr = self._attr(msg.role)
            rows[:0] = [(p, b, attr) for p, b in msg.wrapped(width)]
            if len(rows) >= need:
                break
        end = len(rows) - self.scroll
        return rows[max(0, end - self.out_h):end]

    def draw_output(self) -> None:
        """Draw the visible part of the conversation."""
        self.output_win.erase()
        for y, (prefix, body, attr) in enumerate(self._visible_rows()):
            self._put(self.output_win, y, 0, prefix, attr | curses.A_BOLD)
            self._put(self.output_win, y, text_width(prefix), body, attr)
        self.output_win.noutrefresh()

    def draw_input(self) -> None:
        """Draw the prompt and the editor buffer, and place the cursor."""
        self.input_win.erase()
        text, cursor = self.editor.view(self.width - 3)
        self._put(self.input_win, 0, 0, "> ", curses.A_BOLD)
        self._put(self.input_win, 0, 2, text)
        try:
            self.input_win.move(0, min(2 + cursor, self.width - 1))
        except curses.error:
            pass
        self.input_win.noutrefresh()

    def redraw(self) -> None:
        """Redraw every window."""
        self.draw_title()
        self.draw_output()
        self.draw_status()
        self.draw_input()
        curses.doupdate()
        self.last_render = time.monotonic()

    def render(self, force: bool = False) -> None:
        """Redraw output and status, at most RENDER_INTERVAL apart unless forced."""
        now = time.monotonic()
        if not force and now - self.last_render < RENDER_INTERVAL:
            return
        self.draw_output()
        self.draw_status()
        self.draw_input()
        curses.doupdate()
        self.last_render = now

    def add(self, role: str, text: str, name: str = "") -> Message:
        """Append a message and show it."""
        msg = Message(role, name or {"system": "System"}.get(role, role), text)
        self.messages.append(msg)
        self.render(force=True)
        return msg

    # -- ChatCallbacks -----------------------------------------------------

    def on_thinking(self, text: str) -> None:
        if not self.current or self.current.role != "thinking":
            self.current = Message("thinking", self.client.assistant_name)
            self.messages.append(self.current)
        self.current.text += text
        self.render()

    def on_content(self, text: str) -> None:
        if not self.current or self.current.role != "assistant":
            if not text.strip():
                return  # whitespace before a tool call or after thinking would leave an empty line
            self.current = Message("assistant", self.client.assistant_name)
            self.messages.append(self.current)
        self.current.text += text
        self.render()

    def on_status(self, text: str) -> None:
        self.status_text = text
        self.draw_status()
        self.draw_input()
        curses.doupdate()

    def on_tool_call(self, name: str, args: Dict[str, Any]) -> None:
        shown = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())
        self.current = None
        self.add("tool", f"-> {name}({shown})")

    def on_tool_result(self, name: str, result: str) -> None:
        first = result.strip().splitlines()[0] if result.strip() else "(empty)"
        self.add("tool", f"<- {name}: {first[:120]}")

    # -- conversation ------------------------------------------------------

    def send(self, text: str) -> None:
        """Show the user's message and stream the reply."""
        self.add("user", text, self.client.user_name)
        self.ask(text)

    def ask(self, text: str) -> None:
        """Run a chat completion for text and show the outcome."""
        self.scroll = 0
        self.current = None
        result = self.client.chat_completion(text, self)
        self.status_text = ""
        if result.cancelled:
            if self.current and self.current.role == "assistant":
                self.current.text += " [cancelled]"
            self.add("system", "Reply cancelled.")
        elif result.error:
            self.add("system", result.error)
        elif not result.content and not (self.current and self.current.role == "assistant"):
            self.add("system", "(empty response)")
        self.last_result = result
        self.current = None
        self.render(force=True)

    def run_command(self, text: str) -> bool:
        """Run a slash command; return False when the application should exit."""
        res = self.client.handle_command(text)
        if res.action == "exit":
            return False
        if res.action == "clear":
            self.messages.clear()
            self.last_result = None
        self.scroll = 0
        if res.action == "retry":
            self._drop_last_reply()
            self.draw_title()
            self.ask(res.payload)
            return True
        self.add("system", res.text)
        self.draw_title()
        self.render(force=True)
        return True

    def _drop_last_reply(self) -> None:
        """Remove what followed the last user message on screen."""
        for i in range(len(self.messages) - 1, -1, -1):
            if self.messages[i].role == "user":
                del self.messages[i + 1:]
                return

    # -- input -------------------------------------------------------------

    def _read_key(self) -> Optional[Key]:
        """Read one key; decode escape sequences curses did not (bracketed paste, arrows)."""
        key = self.input_win.get_wch()
        if key != "\x1b":
            return key
        self.input_win.nodelay(True)
        try:
            seq = _read_escape_sequence(self.input_win.get_wch)
        finally:
            self.input_win.nodelay(False)
        if seq == "[200~":
            self.pasting = True
        elif seq == "[201~":
            self.pasting = False
        return ESCAPE_KEYS.get(seq)  # lone Escape and Alt-combinations are ignored

    def _scroll_key(self, key: Key) -> bool:
        page = max(1, self.out_h - 1)
        steps = {curses.KEY_PPAGE: page, curses.KEY_NPAGE: -page, curses.KEY_SR: 1, curses.KEY_SF: -1}
        if key not in steps:
            return False
        self.scroll = max(0, self.scroll + steps[key])
        self.render(force=True)
        return True

    def read_line(self) -> Optional[str]:
        """Edit a line until Enter; return it, or None to exit."""
        while True:
            self.draw_input()
            curses.doupdate()
            try:
                key = self._read_key()
            except KeyboardInterrupt:
                key = "\x03"
            except curses.error:
                continue
            if key is None:
                continue
            if key == curses.KEY_RESIZE:
                self.layout()
                self.redraw()
                continue
            if self._scroll_key(key):
                continue
            if self.pasting and key in ("\r", "\n", "\t"):
                self.editor.insert("\n" if key != "\t" else "    ")
                continue
            action = self.editor.handle_key(key)
            if action == "submit":
                return self.editor.submit()
            if action == "eof":
                return None
            if action == "interrupt":
                if not self.editor.text:
                    return None
                self.editor.clear()
            if action == "complete" and len(self.editor.matches) > 1:
                self.on_status("  ".join(self.editor.matches))
                self.status_text = ""

    # -- main loop ---------------------------------------------------------

    def welcome(self, config_path: Optional[str]) -> None:
        """Show the startup messages."""
        c = self.client
        self.messages.append(Message("system", "System", f"Connected to {c.base_url} using model {c.model}"))
        if config_path:
            self.messages.append(Message("system", "System", f"Configuration: {config_path}"))
        self.messages.append(Message("system", "System",
                                     "Type /help for commands. Enter sends, Ctrl-J adds a newline, "
                                     "PgUp/PgDn scroll, Ctrl-C cancels a reply, Ctrl-D quits."))

    def run(self, config_path: Optional[str] = None) -> None:
        """Run the REPL until the user quits."""
        self.welcome(config_path)
        self.redraw()
        try:
            while True:
                try:
                    text = self.read_line()
                    if text is None:
                        break
                    if not text.strip():
                        continue
                    if text.startswith("/") and not text.startswith("//"):
                        if not self.run_command(text.strip()):
                            break
                    else:
                        self.send(text[1:] if text.startswith("//") else text)
                except KeyboardInterrupt:
                    self.status_text = ""
                    self.render(force=True)
        finally:
            save_history(self.history_path, self.editor.history)


def _set_bracketed_paste(enabled: bool) -> None:
    sys.stdout.write("\x1b[?2004h" if enabled else "\x1b[?2004l")
    sys.stdout.flush()


def main_curses(stdscr: "curses.window", args: argparse.Namespace) -> None:
    """Create the client and run the curses interface (called by curses.wrapper)."""
    curses.nonl()  # lets Enter (\r) and Ctrl-J (\n) be told apart
    curses.curs_set(1)
    client = LLMClient(args.url, args.model, args.key, args.system, args.context,
                       args.stream, args.tools, args.think, args.timeout)
    ui = ChatUI(stdscr, client)
    _set_bracketed_paste(True)
    try:
        ui.run(args.config_path)
    finally:
        _set_bracketed_paste(False)


# ---------------------------------------------------------------------------
# Configuration and entry point
# ---------------------------------------------------------------------------

def find_config_file() -> Optional[str]:
    """Return the first existing file of CONFIG_SEARCH_PATHS, or None."""
    for path in CONFIG_SEARCH_PATHS:
        if os.path.isfile(path):
            return path
    return None


def read_config_file(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Read settings from an INI file (see llm_repl.ini for the format).

    With no path the default locations are searched. Returns a dict with the
    keys url, model, key, system, context, stream, tools, think, timeout
    (only those present and valid); problems are reported on stderr.
    """
    config_path = config_path or find_config_file()
    if not config_path or not os.path.isfile(config_path):
        return {}
    parser = configparser.ConfigParser()
    try:
        parser.read(config_path, encoding="utf-8")
    except (configparser.Error, UnicodeDecodeError) as e:
        print(f"Warning: cannot parse config file {config_path}: {e}", file=sys.stderr)
        return {}
    options = [
        ("url", "server", "url", parser.get),
        ("model", "model", "model", parser.get),
        ("key", "authentication", "api_key", parser.get),
        ("system", "defaults", "system", parser.get),
        ("context", "defaults", "context", parser.getint),
        ("stream", "defaults", "stream", parser.getboolean),
        ("tools", "defaults", "tools", parser.getboolean),
        ("think", "defaults", "think", parser.get),
        ("timeout", "defaults", "timeout", parser.getfloat),
    ]
    config: Dict[str, Any] = {}
    for key, section, option, getter in options:
        if not parser.has_option(section, option):
            continue
        try:
            value = getter(section, option)
        except ValueError as e:
            print(f"Warning: {config_path}: [{section}] {option}: {e}", file=sys.stderr)
            continue
        if isinstance(value, str):
            value = value.strip()
            if not value:
                continue
        config[key] = value
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Terminal chat client for OpenAI-compatible LLM servers (Ollama, llama.cpp, OpenAI...)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Settings are read from the first of: {', '.join(CONFIG_SEARCH_PATHS)}
(or --config FILE). Command-line options override the file. The API key can
also come from the {API_KEY_ENV} environment variable.

Example config:
  [server]
  url = http://localhost:11434/v1
  [model]
  model = llama3
  [authentication]
  api_key =
  [defaults]
  system = You are a helpful assistant.
  context = 5
  stream = true
  tools = false
  think = default
  timeout = 300
""",
    )
    parser.add_argument("--config", help="path to a configuration file")
    parser.add_argument("--url", help="base URL of the API, e.g. http://localhost:11434/v1")
    parser.add_argument("--model", help="model name")
    parser.add_argument("--key", help=f"API key (or set {API_KEY_ENV})")
    parser.add_argument("--system", help="system prompt")
    parser.add_argument("--context", type=int, help=f"conversation turns to keep (default: {DEFAULT_CONTEXT})")
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction, help="stream responses")
    parser.add_argument("--tools", action=argparse.BooleanOptionalAction, help="enable tool calling")
    parser.add_argument("--think", choices=THINK_LEVELS, type=str.lower,
                        help="reasoning effort ('default' sends nothing)")
    parser.add_argument("--timeout", type=float, help=f"read timeout in seconds (default: {DEFAULT_TIMEOUT:g})")
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    return parser


def resolve_settings(args: argparse.Namespace, config: Dict[str, Any], env: Dict[str, str]) -> argparse.Namespace:
    """Merge command line, environment and config file; the command line wins."""
    def pick(name: str, default: Any) -> Any:
        value = getattr(args, name, None)
        return value if value is not None else config.get(name, default)

    think = str(pick("think", "default")).lower()
    if think not in THINK_LEVELS:
        print(f"Warning: unknown think level '{think}', using 'default'", file=sys.stderr)
        think = "default"
    return argparse.Namespace(
        url=pick("url", ""),
        model=pick("model", ""),
        key=args.key or env.get(API_KEY_ENV) or config.get("key", ""),
        system=pick("system", ""),
        context=max(1, int(pick("context", DEFAULT_CONTEXT))),
        stream=bool(pick("stream", False)),
        tools=bool(pick("tools", False)),
        think=think,
        timeout=max(1.0, float(pick("timeout", DEFAULT_TIMEOUT))),
        config_path=None,
    )


def main() -> None:
    """Entry point: parse options, read the config and start the interface."""
    args = build_arg_parser().parse_args()
    if args.config and not os.path.isfile(args.config):
        sys.exit(f"Error: config file not found: {args.config}")
    config_path = args.config or find_config_file()
    settings = resolve_settings(args, read_config_file(config_path), dict(os.environ))
    settings.config_path = config_path
    if not settings.url:
        sys.exit("Error: no URL. Use --url or set [server] url in a config file.")
    if not settings.model:
        sys.exit("Error: no model. Use --model or set [model] model in a config file.")
    try:
        locale.setlocale(locale.LC_ALL, "")
    except locale.Error:
        pass
    os.environ.setdefault("ESCDELAY", "25")  # quick Escape handling
    try:
        curses.wrapper(main_curses, settings)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
