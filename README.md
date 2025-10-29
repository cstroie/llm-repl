# LLM REPL Client

A REPL (Read-Eval-Print Loop) client for Large Language Models based on the OpenAI protocol with tool support.

![LLM REPL Demo](demo.gif)

## Features

- **Dual Interface Modes**:
  - Terminal mode for simple command-line interaction
  - GUI mode (curses-based) for enhanced IRC-like experience
- **Real-time Streaming**: Streaming responses for immediate output
- **Context Management**: Configurable conversation history size
- **Tool Integration**: Built-in tools for web fetching, date/time, and weather
- **Runtime Configuration**: System commands for dynamic settings changes
- **Smart Naming**: Automatic username detection and model-specific assistant naming
- **Scrollable History**: GUI mode supports scrolling through conversation history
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

- `--url` (required): Base URL for the LLM API (e.g., `http://localhost:8080/v1`)
- `--model` (required): Model name to use (e.g., `gemma3:1b`, `llama3:8b`)
- `--key`: API key for authentication (if required by the API)
- `--system`: Custom system prompt to override default behavior
- `--context`: Context size - number of previous messages to keep (default: 5, max: 10)
- `--stream`: Enable streaming responses for real-time output
- `--tools`: Enable tool usage (web fetching, date/time, weather)
- `--gui`: Use curses-based GUI interface instead of terminal mode

### Interface Modes

#### Terminal Mode
Simple command-line interface with basic features:
```bash
python3 llm_repl.py --url http://localhost:8080/v1 --model gemma3:1b --stream
```

#### GUI Mode
Enhanced interface with scrollable history and visual improvements:
```bash
python3 llm_repl.py --url http://localhost:8080/v1 --model gemma3:1b --gui --stream
```

In GUI mode, you can:
- Scroll through conversation history using Page Up/Page Down keys
- See color-coded messages (user, assistant, system)
- View real-time typing indicators

#### Advanced Examples

With tools enabled:
```bash
python3 llm_repl.py --url http://localhost:8080/v1 --model gemma3:1b --tools --stream
```

With custom system prompt:
```bash
python3 llm_repl.py --url http://localhost:8080/v1 --model gemma3:1b --system "You are a helpful assistant specialized in Python programming."
```

With API key authentication:
```bash
python3 llm_repl.py --url https://api.openai.com/v1 --model gpt-4 --key your-api-key --stream
```

## System Commands

- `/exit` or `/quit`: Exit the application
- `/help`: Show available commands
- `/model [NAME]`: Show current model or change to specified model
- `/models`: List available models from the API
- `/nick [NAME]`: Show current nickname or change to specified name
- `/system [PROMPT]`: Show current system prompt or change to specified prompt
- `/url [URL]`: Show current API URL or change to specified URL

## Tool Support

When enabled with `--tools`, the client supports:
- **Web Content Fetching** (`fetch_web`): Retrieve content from URLs
- **Current Date** (`date`): Get the current date
- **Current Time** (`time`): Get the current time
- **Weather Information** (`weather`): Get weather for a specified location

Tools are automatically called by the LLM when appropriate. For example:
- "What's the weather in London?" - Automatically calls the weather tool
- "What's the date today?" - Automatically calls the date tool
- "What does this website say?" - Automatically calls the fetch_web tool

## Configuration

The client automatically detects your system username for personalization. You can change this at runtime using the `/nick` command.

## License

This project is licensed under the GNU General Public License v3.0. See the LICENSE file for details.

## Author

Costin Stroie <costinstroie@eridu.eu.org>

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
