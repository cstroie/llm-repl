# LLM REPL Client

A REPL (Read-Eval-Print Loop) client for Large Language Models based on the OpenAI protocol with tool support.

![LLM REPL Demo](demo.gif)

## Features

- **Curses-based GUI**: Enhanced IRC-like terminal interface with color-coded messages
- **Real-time Streaming**: Streaming responses with thinking phase visualization
- **Context Management**: Configurable conversation history size (1-10 turns)
- **Tool Integration**: Built-in tools for web fetching, date/time, and weather
- **Runtime Configuration**: System commands for dynamic settings changes
- **Smart Naming**: Automatic username detection and model-specific assistant naming
- **Scrollable History**: GUI mode supports scrolling through conversation history
- **Thinking Support**: Configurable reasoning effort (none/low/medium/high)
- **Cross-Platform**: Works on Linux, macOS, and Windows (with proper terminal support)

## Installation

```bash
git clone <repository-url>
cd llm-repl
```

### Requirements

The client requires Python 3.6+ and the following dependencies:
- `requests` - for HTTP API communication
- `curses` - for GUI interface (included with Python on most Unix systems)

### Installation

Install dependencies:
```bash
pip install requests
```

> **Note for Windows users**: The curses library may need to be installed separately. Consider using WSL or a Unix-like environment for full GUI support.

## Usage

### Basic Usage

```bash
python3 llm_repl.py --url <API_URL> --model <MODEL_NAME> [OPTIONS]
```

### Options

- `--url` (required): Base URL for the LLM API (e.g., `http://localhost:11434`, `https://api.openai.com/v1`)
- `--model` (required): Model name to use (e.g., `gemma3:1b`, `llama3:8b`, `gpt-4`)
- `--key`: API key for authentication (if required by the API)
- `--system`: Custom system prompt to override default behavior
- `--context`: Context size - number of previous messages to keep (default: 5, max: 10)
- `--stream`: Enable streaming responses for real-time output
- `--tools`: Enable tool usage (web fetching, date/time, weather)
- `--think`: Reasoning effort level - `none`, `low`, `medium`, or `high` (default: `none`)
- `--config`: Path to configuration file

### Interface

The application uses a curses-based GUI interface by default:

```
+------------------------------------------+
| LLM REPL - gemma                         |
+------------------------------------------+
| You: Hello                               |
| gemma: Hi! How can I help you today?     |
+------------------------------------------+
| User: costin | Model: gemma3:1b | ...    |
+------------------------------------------+
> _
```

In GUI mode, you can:
- Scroll through conversation history using Page Up/Page Down or Arrow keys
- See color-coded messages (green=user, cyan=assistant, yellow=system)
- View real-time typing indicators
- See thinking/reasoning phases (dimmed text)

### Examples

Basic usage with streaming:
```bash
python3 llm_repl.py --url http://localhost:11434 --model gemma3:1b --stream
```

With custom system prompt:
```bash
python3 llm_repl.py --url http://localhost:11434 --model gemma3:1b --system "You are a helpful assistant specialized in Python programming."
```

With API key authentication:
```bash
python3 llm_repl.py --url https://api.openai.com/v1 --model gpt-4 --key your-api-key --stream
```

With tools enabled:
```bash
python3 llm_repl.py --url http://localhost:11434 --model gemma3:1b --tools --stream
```

With reasoning enabled:
```bash
python3 llm_repl.py --url http://localhost:11434 --model gemma3:1b --think high --stream
```

## System Commands

- `/exit` or `/quit`: Exit the application
- `/help`: Show available commands
- `/model [NAME]`: Show current model or change to specified model
- `/models`: List available models from the API
- `/nick [NAME]`: Show current nickname or change to specified name
- `/system [PROMPT]`: Show current system prompt or change to specified prompt
- `/url [URL]`: Show current API URL or change to specified URL
- `/stream ON|OFF`: Enable or disable streaming
- `/think LEVEL`: Set thinking level (none|low|medium|high)
- `/tools ON|OFF`: Enable or disable tools

## Tool Support

When enabled with `--tools` or `/tools on`, the client supports:
- **Web Content Fetching** (`fetch_web`): Retrieve content from URLs
- **Current Date** (`date`): Get the current date
- **Current Time** (`time`): Get the current time
- **Weather Information** (`weather`): Get weather for a specified location

Tools work with Ollama (for supported models) and OpenAI-compatible APIs. Use `/tools on` or `/tools off` to toggle tools at runtime.

Tools are automatically called by the LLM when appropriate. For example:
- "What's the weather in London?" - Automatically calls the weather tool
- "What's the date today?" - Automatically calls the date tool
- "What does this website say?" - Automatically calls the fetch_web tool

## Configuration

Create an `llm_repl.ini` file in the current directory, or use `~/.llm_repl.ini`:

```ini
[server]
url = http://localhost:11434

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
```

Command line arguments always override config file settings.

The client automatically detects your system username for personalization. You can change this at runtime using the `/nick` command.

## License

This project is licensed under the GNU General Public License v3.0. See the LICENSE file for details.

## Author

Costin Stroie <costinstroie@eridu.eu.org>

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.