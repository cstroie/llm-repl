# LLM REPL Client

A terminal chat client for Large Language Models that speak the OpenAI
chat-completions protocol: Ollama, llama.cpp, vLLM, LM Studio, OpenAI and others.

## Features

- **Curses interface**: IRC-like layout with colour-coded speakers, scrollback and a status bar
- **Streaming**: replies appear as they are generated; reasoning ("thinking") is shown dimmed
- **Tool calling**: web fetch, date, time and weather, in streaming and non-streaming mode
- **Line editor**: Unicode input, cursor keys, input history saved between sessions, Tab completion of commands, multi-line paste
- **Cancel and resize**: Ctrl-C stops a reply and keeps what arrived; the layout follows terminal resizes
- **Statistics**: duration, tokens and tokens/second of the last reply in the status bar
- **Runtime commands**: change model, URL, prompt, streaming, tools and reasoning without restarting
- **Transcripts**: `/save` writes the conversation as Markdown
- **Configuration**: INI file, command-line options and an environment variable for the API key

## Installation

```bash
git clone <repository-url>
cd llm_repl
pip install -r requirements.txt
```

Requires Python 3.9+ and `requests`. `curses` is part of Python on Linux and
macOS; on Windows use WSL.

## Usage

```bash
python3 llm_repl.py --url <API_URL> --model <MODEL_NAME> [OPTIONS]
```

| Option | Meaning |
|---|---|
| `--url URL` | Base URL of the API, e.g. `http://localhost:11434/v1` (Ollama needs the `/v1`) |
| `--model NAME` | Model name, e.g. `gemma3:1b`, `llama3:8b`, `gpt-4o` |
| `--key KEY` | API key, if the server needs one (or set `LLM_REPL_API_KEY`) |
| `--system PROMPT` | System prompt |
| `--context N` | Conversation turns sent to the model (default 5) |
| `--stream` / `--no-stream` | Stream replies |
| `--tools` / `--no-tools` | Offer the built-in tools to the model |
| `--think LEVEL` | Reasoning effort: `default`, `none`, `minimal`, `low`, `medium`, `high` |
| `--timeout SECONDS` | Read timeout for a reply (default 300) |
| `--config FILE` | Configuration file to use |
| `--version` | Show the version |

`--think default` sends no `reasoning_effort` at all and lets the server decide;
`none` explicitly asks the model not to reason.

### Examples

```bash
# Ollama with streaming
python3 llm_repl.py --url http://localhost:11434/v1 --model gemma3:1b --stream

# Tools and reasoning
python3 llm_repl.py --url http://localhost:11434/v1 --model qwen3:8b --tools --think low --stream

# OpenAI, key from the environment
export LLM_REPL_API_KEY=sk-...
python3 llm_repl.py --url https://api.openai.com/v1 --model gpt-4o-mini --stream
```

## Interface

```
 LLM REPL - gemma (gemma3:1b)                   http://localhost:11434/v1
System: Connected to http://localhost:11434/v1 using model gemma3:1b
costin: Hello
gemma: Hi! How can I help you today?
 costin | Stream: ON | Tools: ON | Ctx: 5      0.8s, 9 tok, 11.3 tok/s
> _
```

Green is you, cyan is the model, yellow is the system; reasoning and tool calls
are dimmed.

### Keys

| Key | Action |
|---|---|
| Enter | Send |
| Ctrl-J | Insert a newline (pasted multi-line text is kept as one message) |
| Up / Down | Previous / next input (history is kept in `~/.llm_repl_history`) |
| Tab | Complete a `/command` |
| PgUp / PgDn | Scroll the conversation |
| Left / Right, Home / End, Ctrl-A / Ctrl-E | Move the cursor |
| Backspace, Delete, Ctrl-U, Ctrl-K, Ctrl-W | Delete character, to line start, to line end, word |
| Ctrl-C | Cancel the reply being generated; clear the line; quit on an empty line |
| Ctrl-D | Quit (on an empty line) |

To send a message that starts with `/`, type `//`.

## Commands

| Command | Action |
|---|---|
| `/help` | Show commands and keys |
| `/exit`, `/quit` | Quit |
| `/clear` | Forget the conversation and clear the screen |
| `/retry` | Regenerate the last answer |
| `/save [FILE]` | Save the conversation as Markdown (default `llm_repl-YYYYmmdd-HHMMSS.md`) |
| `/context [N]` | Show or set the number of turns sent |
| `/model [NAME]` | Show or change the model |
| `/models` | List the models the server offers |
| `/nick [NAME]` | Show or change your nickname |
| `/system [PROMPT]` | Show or change the system prompt |
| `/url [URL]` | Show or change the API URL |
| `/stream [on\|off]` | Show or toggle streaming |
| `/tools [on\|off]` | Show or toggle tools |
| `/think [LEVEL]` | Show or set the reasoning effort |

## Tools

With `--tools` or `/tools on` the model can call:

- **fetch_web**: fetch a web page; HTML is converted to plain text (first 4000 characters)
- **date**, **time**: the local date and time
- **weather**: current weather from [wttr.in](https://wttr.in)

Tool calls and a summary of their results appear in the conversation. The model
needs tool-calling support (for Ollama, models marked "tools").

## Configuration

Settings are read from the first of `./llm_repl.ini`, `~/.llm_repl.ini` and
`~/.config/llm_repl.ini`, or from `--config FILE`. Command-line options override
the file. The API key is taken from `--key`, then `LLM_REPL_API_KEY`, then the file.

```ini
[server]
url = http://localhost:11434/v1

[model]
model = gemma3:1b

[authentication]
api_key =

[defaults]
system = You are a concise chat bot. Provide brief, clear responses without unnecessary elaboration.
context = 5
stream = true
tools = true
think = low
timeout = 300
```

## Development

```bash
pip install pytest
pytest tests/ -v
```

The tests use fake HTTP sessions and need no server or terminal.

## License

GNU General Public License v3.0 or later; see [LICENSE](LICENSE).

## Author

Costin Stroie <costinstroie@eridu.eu.org>
