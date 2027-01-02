# AGENTS.md - Agent Coding Guidelines for LLM REPL

This file provides guidelines for agentic coding agents working on this project.

## Project Overview

LLM REPL is a Python-based REPL client for Large Language Models (Ollama, OpenAI-compatible APIs). Single-file application (llm_repl.py - ~1700 lines) with curses-based GUI.

Layout of llm_repl.py: text helpers (wrap_text, html_to_text, format_request_error),
LLMClient (HTTP, reply/tool loop, commands, tools), LineEditor (pure input logic),
ChatUI (curses drawing, ChatCallbacks implementation), config/CLI (read_config_file,
resolve_settings, main). The client never touches curses: it reports progress through
ChatCallbacks, so it can be tested without a terminal.

## Build/Lint/Test Commands

### Running the Application
```bash
python3 llm_repl.py --url <URL> --model <MODEL> [OPTIONS]
```

### Linting
```bash
ruff check llm_repl.py
flake8 llm_repl.py --max-line-length=120
```

### Testing
```bash
pip install pytest
pytest tests/ -v
pytest tests/test_filename.py::test_function_name -v
```

### Format Checking
```bash
black --check llm_repl.py
ruff format --check llm_repl.py
```

## Code Style Guidelines

### Imports
- Standard library first, then third-party, then local
- Group: import statements before from imports
- Sort alphabetically within groups

```python
import argparse
import json
import sys
import datetime
import getpass
import re
import shutil
from typing import List, Dict, Any
import curses
import textwrap
import urllib.parse
import configparser
import os
import requests
```

### Formatting
- Max line length: 100-120 characters
- 4 spaces for indentation (no tabs)
- Spaces around operators: x = 1 + 2
- 2 blank lines between functions/classes

### Type Hints
- Use type hints for all function parameters/returns
- Prefer List, Dict, Any from typing module
- Use Optional[type] instead of type | None

### Naming Conventions
- Variables/functions: snake_case (user_input)
- Classes: PascalCase (LLMClient)
- Constants: UPPER_SNAKE_CASE (MAX_CHARS = 2000)
- Private methods: prefix with underscore (_helper)

### Function Design
- Keep functions small (< 50 lines)
- Use docstrings for all public functions
- Required params before optional ones

### Error Handling
- Use specific exception types (ValueError, requests.exceptions.RequestException)
- Provide informative error messages with context
- Return error messages rather than raising when appropriate

### GUI (Curses) Guidelines
- Handle curses errors with try/except
- Use curses.error to catch curses-specific errors
- Initialize colors at startup with fallbacks
- Test in actual terminal

### Braces
- Use K&R style (opening brace on same line)
- Always use braces for multi-line blocks

### Comments
- Explain WHY, not WHAT
- Keep comments up-to-date
- Use TODO for incomplete work: # TODO: add tests

### Configuration
- Use INI format
- Store in: llm_repl.ini, ~/.llm_repl.ini, or ~/.config/llm_repl.ini
- Never hardcode API keys

## File Structure

```
llm_repl/
├── llm_repl.py          # Main application
├── llm_repl.ini         # Configuration
├── README.md            # Documentation
├── requirements.txt     # Runtime dependencies
├── LICENSE              # GPLv3
└── tests/               # pytest suite (fake HTTP sessions, no server needed)
```

## Common Patterns

- UI state lives on the ChatUI instance (no module-level globals)
- Curses-based GUI with window management
- API client pattern (LLMClient class)
- Tool/function calling for external actions
- Streaming support for real-time output

## Known Issues

- LSP shows false positives for global variable usage
- Windows support limited (curses differences)

Contact: Costin Stroie <costinstroie@eridu.eu.org>
