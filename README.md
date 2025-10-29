# LLM REPL Client

A REPL (Read-Eval-Print Loop) client for Large Language Models based on the OpenAI protocol with tool support.

## Features

- Interactive chat interface with LLMs
- Support for both terminal and GUI (curses-based) modes
- Streaming responses for real-time output
- Context management with configurable history size
- Tool integration (web fetching, date/time, weather)
- System commands for runtime configuration
- Automatic username detection from system
- Model-specific assistant naming

## Installation

```bash
git clone <repository-url>
cd llm-repl
```

The client requires Python 3 and the following dependencies:
- requests
- curses (usually included with Python)

Install dependencies:
```bash
pip install requests
```

## Usage

### Basic Usage

```bash
python3 llm_repl.py --url <API_URL> --model <MODEL_NAME>
```

### Options

- `--url` (required): Base URL for the LLM API (e.g., http://localhost:8080/v1)
- `--model` (required): Model name to use (e.g., gemma3:1b)
- `--key`: API key for authentication (if required)
- `--system`: Custom system prompt
- `--context`: Context size (default: 5)
- `--stream`: Enable streaming responses
- `--tools`: Enable tool usage
- `--gui`: Use curses-based GUI interface

### Examples

#### Terminal Mode
```bash
python3 llm_repl.py --url http://localhost:8080/v1 --model gemma3:1b --stream
```

#### GUI Mode
```bash
python3 llm_repl.py --url http://localhost:8080/v1 --model gemma3:1b --gui --stream
```

#### With Tools Enabled
```bash
python3 llm_repl.py --url http://localhost:8080/v1 --model gemma3:1b --tools --stream
```

## System Commands

- `/exit` or `/quit`: Exit the application
- `/help`: Show available commands
- `/model [NAME]`: Show or change model
- `/models`: List available models
- `/nick [NAME]`: Show or change nickname
- `/system [PROMPT]`: Show or change system prompt
- `/url [URL]`: Show or change API URL

## Tool Support

When enabled with `--tools`, the client supports:
- Web content fetching (`fetch_web`)
- Current date (`date`)
- Current time (`time`)
- Weather information (`weather`)

## License

This project is licensed under the GNU General Public License v3.0. See the LICENSE file for details.

## Author

Costin Stroie <costinstroie@eridu.eu.org>
