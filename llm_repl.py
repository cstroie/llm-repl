#!/usr/bin/env python3
"""
LLM REPL - Interactive Command Line Client for Large Language Models

A feature-rich REPL (Read-Eval-Print Loop) client for interacting with Large Language
Models through a unified API interface. Supports multiple LLM providers including Ollama,
OpenAI-compatible endpoints, and other APIs following the OpenAI protocol.

Features:
- Interactive terminal and GUI (curses) interfaces
- Configuration file support with INI format
- Tool/function calling capabilities (web fetching, weather, date/time)
- Model management for Ollama (list, show, pull models)
- Streaming responses for real-time interaction
- Command system for session management
- Input validation and sanitization
- Comprehensive error handling and logging

Supported LLM Providers:
- Ollama (http://localhost:11434)
- OpenAI-compatible APIs
- Custom OpenAI protocol endpoints

Tools Available:
- fetch_web: Fetch and summarize web content
- date: Get current date
- time: Get current time
- weather: Get weather information for any location

Usage Examples:
  # Basic usage with Ollama
  python llm_repl.py --url http://localhost:11434 --model llama3

  # With configuration file
  python llm_repl.py

  # With GUI mode and tools
  python llm_repl.py --gui --tools

  # With custom system prompt
  python llm_repl.py --system "You are a helpful coding assistant"

Configuration:
  Create ~/.llm_repl.ini or llm_repl.ini in the current directory with your settings.
  See the example configuration in the main() function help text.

Commands:
  /help          Show available commands
  /model         Show current model details or change model
  /models        List available models
  /pull NAME     Pull a new model from Ollama
  /url URL       Show or change API endpoint
  /nick NAME     Show or change user nickname
  /system PROMPT Show or change system prompt
  /exit, /quit   Exit the application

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
from http import client
import json
import requests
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


# Global scroll position for managing display offset
scroll_pos = 0

class LLMClient:
    """Client for interacting with LLM APIs supporting OpenAI protocol with tool usage capabilities."""

    def __init__(self, base_url: str, model: str, api_key: str = "", system_prompt: str = "", context_size: int = 5, stream: bool = False, tools_enabled: bool = False):
        """
        Initialize the LLM client with connection parameters and capabilities.

        This constructor sets up the client with all necessary parameters for communicating
        with LLM APIs, including authentication, system prompts, context management,
        streaming capabilities, and tool usage.

        Args:
            base_url (str): Base URL for the LLM API endpoint (e.g., 'http://localhost:11434')
            model (str): Model name to use for completions (e.g., 'llama3', 'gpt-4')
            api_key (str): API key for authentication with the LLM service (default: "")
            system_prompt (str): System prompt that defines the AI's behavior and personality.
                               If empty, defaults to a concise chat bot personality.
            context_size (int): Number of conversation turns to maintain in history (default: 5).
                              Each turn includes both user and assistant messages.
            stream (bool): Enable streaming response mode for real-time text generation (default: False).
                         When True, responses are streamed token by token.
            tools_enabled (bool): Enable tool usage capabilities for function calling (default: False).
                                When True, the client can call external tools like web fetching, weather, etc.
        """
        # Set default system prompt if none provided
        if not system_prompt:
            system_prompt = "You are a concise chat bot. Provide brief, clear responses without unnecessary elaboration."
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.context_size = min(context_size, 10)
        self.stream = stream
        self.tools_enabled = tools_enabled
        # Use system username as default user name
        try:
            self.user_name = getpass.getuser()
        except Exception:
            self.user_name = "YOU"  # Fallback to default
        # Use first alphanumeric part of model name as assistant name
        self.assistant_name = re.sub(r'[^a-zA-Z0-9].*$', '', model) or "LLM"
        self.conversation_history: List[Dict[str, str]] = []

        # Define available tools (only if tools are enabled)
        if self.tools_enabled:
            self.tools = {
                "fetch_web": self.fetch_web,
                "date": self.get_date,
                "time": self.get_time,
                "weather": self.get_weather
            }

            # Tool definitions for the LLM
            self.tool_definitions = [
                {
                    "type": "function",
                    "function": {
                        "name": "fetch_web",
                        "description": "Fetch content from a web URL",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "url": {
                                    "type": "string",
                                    "description": "The URL to fetch"
                                }
                            },
                            "required": ["url"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "date",
                        "description": "Get the current date",
                        "parameters": {
                            "type": "object",
                            "properties": {}
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "time",
                        "description": "Get the current time",
                        "parameters": {
                            "type": "object",
                            "properties": {}
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "description": "Get weather information for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "The location to get weather for"
                                }
                            },
                            "required": ["location"]
                        }
                    }
                }
            ]
        else:
            self.tools = {}
            self.tool_definitions = []

    def add_to_history(self, role: str, content: str):
        """
        Add a message to conversation history.

        Args:
            role (str): Role of the message sender (user, assistant, system, tool)
            content (str): Content of the message
        """
        self.conversation_history.append({"role": role, "content": content})
        # Keep only the last N messages
        if len(self.conversation_history) > self.context_size * 2:
            self.conversation_history = self.conversation_history[-(self.context_size * 2):]

    def get_messages(self) -> List[Dict[str, str]]:
        """
        Get messages with system prompt.

        Returns:
            List[Dict[str, str]]: List of messages including system prompt
        """
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self.conversation_history)
        return messages

    def handle_command(self, command: str) -> str:
        """
        Handle system commands that start with '/'.

        Args:
            command (str): Command string starting with '/'

        Returns:
            str: Command result or "EXIT_COMMAND" for exit commands
        """
        # Remove the leading '/' and split into command and argument
        command_parts = command[1:].strip().split(maxsplit=1)
        command_name = command_parts[0]
        command_arg = command_parts[1] if len(command_parts) > 1 else None

        if command_name == "exit" or command_name == "quit":
            # Special command to exit - return special marker
            return "EXIT_COMMAND"
        elif command_name == "models":
            result = self.list_models()
            return result
        elif command_name == "model":
            if command_arg:
                self.model = command_arg
                result = f"Model changed to: {self.model}"
            else:
                result = self.show_model()
            return result
        elif command_name == "pull":
            if command_arg:
                result = self.pull_model(command_arg)
                return result
            else:
                result = "Usage: /pull <model_name>. Example: /pull llama3:1b"
                return result
        elif command_name == "url":
            if command_arg:
                self.base_url = command_arg.rstrip('/')
                result = f"URL changed to: {self.base_url}"
            else:
                result = f"Current URL: {self.base_url}"
            return result
        elif command_name == "nick":
            if command_arg:
                self.user_name = command_arg
                result = f"Nickname changed to: {self.user_name}"
            else:
                result = f"Current nickname: {self.user_name}"
            return result
        elif command_name == "system":
            if command_arg:
                self.system_prompt = command_arg
                result = f"System prompt changed to: {self.system_prompt}"
            else:
                result = f"Current system prompt: {self.system_prompt}"
            return result
        elif command_name == "help":
            result = self.show_help()
            return result
        else:
            result = f"Unknown command: /{command_name}. Available commands: /exit, /help, /model, /models, /nick, /pull, /quit, /system, /url"
            return result

    def show_model(self) -> str:
        """
        Show detailed information about the current model.

        Returns:
            str: Detailed model information
        """
        try:
            # Check if this is an Ollama endpoint
            if "ollama" in self.base_url.lower() or ":11434" in self.base_url:
                # Remove any 'v1/' from the base URL for Ollama API calls
                ollama_base_url = self.base_url
                if ollama_base_url.endswith('/v1'):
                    ollama_base_url = ollama_base_url[:-3]  # Remove '/v1'
                elif '/v1/' in ollama_base_url:
                    ollama_base_url = ollama_base_url.replace('/v1/', '/')

                headers = {"Content-Type": "application/json"}
                payload = {"name": self.model}

                response = requests.post(
                    f"{ollama_base_url}/api/show",
                    headers=headers,
                    json=payload,
                    timeout=10
                )
                response.raise_for_status()

                try:
                    data = response.json()
                except json.JSONDecodeError as e:
                    return f"Error: Ollama API returned invalid JSON when showing model '{self.model}'. Details: {str(e)}"

                # Build detailed model information
                model_info = []

                # Basic model info
                if "name" in data:
                    model_info.append(f"Model: {data['name']}")
                else:
                    model_info.append(f"Model: {self.model}")

                # Model family and format
                if "details" in data and isinstance(data["details"], dict):
                    details = data["details"]
                    if "parent_model" in details:
                        model_info.append(f"Parent Model: {details['parent_model']}")
                    if "format" in details:
                        model_info.append(f"Format: {details['format']}")
                    if "family" in details:
                        model_info.append(f"Family: {details['family']}")
                    if "families" in details and details["families"]:
                        model_info.append(f"Families: {', '.join(details['families'])}")
                    if "parameter_size" in details:
                        model_info.append(f"Parameter Size: {details['parameter_size']}")
                    if "quantization_level" in details:
                        model_info.append(f"Quantization: {details['quantization_level']}")

                # Model file info
                if "model_file" in data:
                    model_info.append(f"Model File: {data['model_file']}")

                # Model size
                if "size" in data:
                    model_info.append(f"Size: {self._format_bytes(data['size'])}")

                # System prompt
                if "system" in data:
                    model_info.append(f"System Prompt: {data['system']}")

                # Template
                if "template" in data:
                    model_info.append(f"Template: {data['template']}")

                # Modified at
                if "modified_at" in data:
                    model_info.append(f"Modified: {data['modified_at']}")

                # Description
                if "description" in data:
                    model_info.append(f"Description: {data['description']}")

                # License
                if "license" in data:
                    model_info.append(f"License: {data['license']}")

                # Capabilities
                if "capabilities" in data and data["capabilities"]:
                    model_info.append(f"Capabilities: {', '.join(data['capabilities'])}")

                return "\n".join(model_info)

            else:
                # For non-Ollama endpoints, provide basic information
                return f"Model: {self.model}\nEndpoint: {self.base_url}"

        except requests.exceptions.HTTPError as e:
            if hasattr(e, 'response') and e.response is not None:
                status_code = e.response.status_code
                if status_code == 404:
                    return f"Error: Model '{self.model}' not found in Ollama. Please check the model name with '/models'."
                elif status_code >= 500:
                    return f"Error: Ollama server error when showing model '{self.model}'. Please try again later. Status code: {status_code}"
                else:
                    return f"Error: HTTP error {status_code} when showing model '{self.model}'. Please check the model name and try again."
            else:
                return f"Error: HTTP error when showing model '{self.model}': {str(e)}"
        except requests.exceptions.Timeout:
            return f"Error: Timeout when showing model '{self.model}'. The operation took too long."
        except requests.exceptions.ConnectionError as e:
            return f"Error: Connection failed when showing model '{self.model}'. Please check: 1) Ollama is running, 2) The URL is correct, 3) You have internet connectivity. Details: {str(e)}"
        except Exception as e:
            return f"Error: Unexpected error when showing model '{self.model}': {str(e)}"

    def _format_bytes(self, size: int) -> str:
        """
        Format bytes to human readable format.

        Args:
            size (int): Size in bytes

        Returns:
            str: Human readable size string
        """
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size < 1024.0:
                return f"{size:.1f} {unit}"
            size /= 1024.0
        return f"{size:.1f} PB"

    def show_help(self) -> str:
        """
        Show available commands.

        Returns:
            str: Help text with available commands
        """
        help_text = """
Available commands:
  /exit          - Exit the application
  /help          - Show this help message
  /model         - Show current model details
  /model NAME    - Change to model NAME
  /models        - List available models
  /nick          - Show current nickname
  /nick NAME     - Change nickname to NAME
  /pull NAME     - Pull a new model from Ollama (Ollama endpoints only)
  /quit          - Exit the application
  /system        - Show current system prompt
  /system PROMPT - Change system prompt to PROMPT
  /url           - Show current API URL
  /url URL       - Change API URL to URL
        """.strip()
        return help_text

    def list_models(self) -> str:
        """
        List available models from the LLM API.

        Returns:
            str: List of available models or error message
        """
        try:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            response = requests.get(f"{self.base_url}/models", headers=headers, timeout=10)
            response.raise_for_status()

            try:
                data = response.json()
            except json.JSONDecodeError as e:
                return f"Error: Server at '{self.base_url}' returned invalid JSON when fetching models. Please verify the endpoint supports the '/models' path and returns valid JSON. Details: {str(e)}"

            if "data" in data:
                if not isinstance(data["data"], list):
                    return f"Error: Invalid models response format from '{self.base_url}'. Expected 'data' to be a list, got {type(data['data'])}"

                models = []
                for model in data["data"]:
                    if isinstance(model, dict) and "id" in model:
                        models.append(model["id"])
                    else:
                        return f"Error: Invalid model entry in response from '{self.base_url}'. Each model should have an 'id' field."

                if not models:
                    return f"No models available at '{self.base_url}'. This may be normal for some API endpoints that don't expose model listings."

                return "Available models:\n" + "\n".join(f"  - {model}" for model in models)
            else:
                return f"Error: Models endpoint at '{self.base_url}' returned unexpected format. Expected 'data' field in response. This API may not support model listing or use a different format."

        except requests.exceptions.HTTPError as e:
            if hasattr(e, 'response') and e.response is not None:
                status_code = e.response.status_code
                if status_code == 401:
                    return f"Error: Authentication failed when fetching models. Please check your API key for '{self.base_url}'. Status code: {status_code}"
                elif status_code == 404:
                    return f"Error: Models endpoint not found at '{self.base_url}/models'. This API may not support model listing or use a different path."
                elif status_code == 429:
                    return f"Error: Rate limit exceeded when fetching models. Please try again later. Status code: {status_code}"
                elif status_code >= 500:
                    return f"Error: Server error when fetching models from '{self.base_url}'. The service may be temporarily unavailable. Status code: {status_code}"
                else:
                    return f"Error: HTTP error {status_code} when fetching models from '{self.base_url}'. Please check the endpoint configuration."
            else:
                return f"Error: HTTP error when fetching models from '{self.base_url}': {str(e)}"
        except requests.exceptions.Timeout:
            return f"Error: Timeout when fetching models from '{self.base_url}'. The server took too long to respond. Please try again or check your connection."
        except requests.exceptions.ConnectionError as e:
            return f"Error: Connection failed when fetching models from '{self.base_url}'. Please check: 1) The server is running, 2) The URL is correct, 3) You have internet connectivity. Details: {str(e)}"
        except Exception as e:
            return f"Error processing models response from '{self.base_url}': {str(e)}"

    def pull_model(self, model_name: str) -> str:
        """
        Pull a new model from Ollama.

        Args:
            model_name (str): Name of the model to pull

        Returns:
            str: Result message
        """
        # Check if this is an Ollama endpoint
        if "ollama" not in self.base_url.lower() and ":11434" not in self.base_url:
            return f"Error: /pull command only works with Ollama endpoints. Current endpoint: {self.base_url}"

        # Remove any 'v1/' from the base URL for Ollama API calls
        ollama_base_url = self.base_url
        if ollama_base_url.endswith('/v1'):
            ollama_base_url = ollama_base_url[:-3]  # Remove '/v1'
        elif '/v1/' in ollama_base_url:
            ollama_base_url = ollama_base_url.replace('/v1/', '/')

        try:
            headers = {"Content-Type": "application/json"}
            payload = {"name": model_name}

            response = requests.post(
                f"{ollama_base_url}/api/pull",
                headers=headers,
                json=payload,
                timeout=300  # Model pulling can take a long time
            )
            response.raise_for_status()

            # Ollama returns streaming response during model pull
            # For now, just return success message
            return f"Successfully started pulling model '{model_name}'. This may take several minutes depending on the model size. You can check the status with /models once complete."

        except requests.exceptions.HTTPError as e:
            if hasattr(e, 'response') and e.response is not None:
                status_code = e.response.status_code
                if status_code == 404:
                    return f"Error: Ollama API endpoint not found at '{ollama_base_url}/api/pull'. Please check that Ollama is running and the URL is correct."
                elif status_code >= 500:
                    return f"Error: Ollama server error when pulling model '{model_name}'. Please try again later. Status code: {status_code}"
                else:
                    return f"Error: HTTP error {status_code} when pulling model '{model_name}'. Please check the model name and try again."
            else:
                return f"Error: HTTP error when pulling model '{model_name}': {str(e)}"
        except requests.exceptions.Timeout:
            return f"Error: Timeout when pulling model '{model_name}'. The operation took too long. Try again later or check your internet connection."
        except requests.exceptions.ConnectionError as e:
            return f"Error: Connection failed when pulling model '{model_name}'. Please check: 1) Ollama is running, 2) The URL is correct, 3) You have internet connectivity. Details: {str(e)}"
        except Exception as e:
            return f"Error: Unexpected error when pulling model '{model_name}': {str(e)}"

    def chat_completion(self, user_input: str, stdscr: any = None, output_lines: list = [], update_display: callable = None) -> str:
        """
        Send user input to the LLM and get a completion response.

        This method handles the core conversation flow, including:
        - Adding user input to conversation history
        - Making API requests to the LLM service
        - Processing tool calls if enabled
        - Handling streaming responses for GUI mode
        - Error handling and recovery

        Args:
            user_input (str): The text input from the user to send to the LLM
            stdscr (any): Curses screen object for GUI mode (default: None).
                         Used for real-time display updates during streaming.
            output_lines (list): List of (speaker, text) tuples for GUI mode (default: []).
                               Stores conversation history for display.
            update_display (callable): Function to call for updating the GUI display (default: None).
                                     Used during streaming to show partial responses.

        Returns:
            str: The LLM's response text, or an error message if something went wrong.
                 Returns empty string if streaming mode is active (response shown via callbacks).

        Raises:
            requests.exceptions.RequestException: For network-related errors
            json.JSONDecodeError: For invalid API responses
        """
        # Add user message to history
        self.add_to_history("user", user_input)

        # Check if we're using Ollama (based on common Ollama patterns)
        # Ollama has limited tool support, so we disable tools for Ollama endpoints
        is_ollama = "ollama" in self.base_url.lower() or ":11434" in self.base_url

        # Prepare payload for the LLM API request
        payload = {
            "model": self.model,
            "messages": self.get_messages(),
            "stream": self.stream
        }

        # Add tool parameters only if tools are enabled and not using Ollama
        # This ensures compatibility with APIs that support the OpenAI tools format
        if self.tools_enabled and not is_ollama:
            payload["tools"] = self.tool_definitions
            payload["tool_choice"] = "auto"

        # Make the request
        try:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                stream=self.stream,
                timeout=30  # Add timeout to prevent hanging
            )
            response.raise_for_status()

            if self.stream:
                return self.handle_streaming_response(response, stdscr=stdscr, output_lines=output_lines, update_display_func=update_display)
            else:
                try:
                    data = response.json()
                except json.JSONDecodeError as e:
                    return f"Error: Server returned invalid JSON response. Please check if the API endpoint '{self.base_url}' is correct and supports the OpenAI protocol. Details: {str(e)}"

                if "choices" not in data or len(data["choices"]) == 0:
                    return f"Error: Invalid response format from server. The 'choices' field is missing or empty. Please verify that your API endpoint '{self.base_url}' is compatible with the OpenAI protocol."

                choice = data["choices"][0]
                if "message" not in choice:
                    return f"Error: Invalid response format from server. The 'message' field is missing from the first choice. Please check your API endpoint configuration."

                message = choice["message"]

                # Check if the model wants to call a tool
                if "tool_calls" in message and self.tools_enabled:
                    tool_calls = message["tool_calls"]
                    # Add the assistant's response to history (may be empty if only tool calls)
                    self.add_to_history("assistant", message["content"] if message["content"] else "")

                    # Process each tool call requested by the model
                    for tool_call in tool_calls:
                        if "function" not in tool_call:
                            self.add_to_history("tool", "Error: Malformed tool call - missing 'function' field")
                            continue

                        function_name = tool_call["function"].get("name", "unknown")
                        if "arguments" not in tool_call["function"]:
                            self.add_to_history("tool", f"Error: Tool '{function_name}' call missing 'arguments' field")
                            continue

                        try:
                            function_args = json.loads(tool_call["function"]["arguments"])
                        except json.JSONDecodeError as e:
                            self.add_to_history("tool", f"Error: Invalid JSON in arguments for tool '{function_name}': {str(e)}")
                            continue

                        # Execute the tool if it exists
                        if function_name not in self.tools:
                            self.add_to_history("tool", f"Error: Unknown tool '{function_name}'. Available tools: {', '.join(self.tools.keys())}")
                            continue

                        try:
                            result = self.tools[function_name](**function_args)
                            # Add tool response to history for context in next call
                            self.add_to_history("tool", f"Tool {function_name} result: {result}")
                        except TypeError as e:
                            self.add_to_history("tool", f"Error: Invalid arguments for tool '{function_name}'. Expected parameters don't match: {str(e)}")
                        except Exception as e:
                            # Handle tool execution errors gracefully
                            error_msg = f"Error calling {function_name}: {str(e)}"
                            self.add_to_history("tool", error_msg)

                    # Get final response after tool calls using iterative approach
                    # Add a safeguard to prevent infinite loops
                    max_tool_iterations = 5
                    for iteration in range(max_tool_iterations):
                        # Make another API call to get the final response
                        try:
                            final_response = requests.post(
                                f"{self.base_url}/chat/completions",
                                headers=headers,
                                json=payload,
                                stream=False,
                                timeout=30
                            )
                            final_response.raise_for_status()

                            try:
                                final_data = final_response.json()
                            except json.JSONDecodeError as e:
                                return f"Error: Server returned invalid JSON in tool iteration {iteration + 1}. Details: {str(e)}"

                            if "choices" not in final_data or len(final_data["choices"]) == 0:
                                return f"Error: Invalid response format in tool iteration {iteration + 1}. The 'choices' field is missing or empty."

                            final_choice = final_data["choices"][0]
                            if "message" not in final_choice:
                                return f"Error: Invalid response format in tool iteration {iteration + 1}. The 'message' field is missing from the first choice."

                            final_message = final_choice["message"]

                            # Check if there are more tool calls
                            if "tool_calls" in final_message and self.tools_enabled:
                                # Process additional tool calls
                                additional_tool_calls = final_message["tool_calls"]
                                # Add the intermediate assistant response to history
                                self.add_to_history("assistant", final_message["content"] if final_message["content"] else "")

                                # Process each additional tool call
                                for tool_call in additional_tool_calls:
                                    if "function" not in tool_call:
                                        self.add_to_history("tool", f"Error: Malformed tool call in iteration {iteration + 1} - missing 'function' field")
                                        continue

                                    function_name = tool_call["function"].get("name", "unknown")
                                    if "arguments" not in tool_call["function"]:
                                        self.add_to_history("tool", f"Error: Tool '{function_name}' call in iteration {iteration + 1} missing 'arguments' field")
                                        continue

                                    try:
                                        function_args = json.loads(tool_call["function"]["arguments"])
                                    except json.JSONDecodeError as e:
                                        self.add_to_history("tool", f"Error: Invalid JSON in arguments for tool '{function_name}' in iteration {iteration + 1}: {str(e)}")
                                        continue

                                    if function_name in self.tools:
                                        try:
                                            result = self.tools[function_name](**function_args)
                                            self.add_to_history("tool", f"Tool {function_name} result: {result}")
                                        except TypeError as e:
                                            self.add_to_history("tool", f"Error: Invalid arguments for tool '{function_name}' in iteration {iteration + 1}: {str(e)}")
                                        except Exception as e:
                                            error_msg = f"Error calling {function_name} in iteration {iteration + 1}: {str(e)}"
                                            self.add_to_history("tool", error_msg)
                                # Continue to next iteration to get final response
                                continue
                            else:
                                # No more tool calls, return the final response
                                content = final_message["content"]
                                self.add_to_history("assistant", content)
                                return content

                        except requests.exceptions.HTTPError as e:
                            if hasattr(e, 'response') and e.response is not None:
                                status_code = e.response.status_code
                                if status_code == 401:
                                    return f"Error: Authentication failed. Please check your API key for endpoint '{self.base_url}'. Status code: {status_code}"
                                elif status_code == 404:
                                    return f"Error: API endpoint not found. Please verify the URL '{self.base_url}' is correct and the '/chat/completions' endpoint exists. Status code: {status_code}"
                                elif status_code == 429:
                                    return f"Error: Rate limit exceeded. Please try again later or reduce request frequency. Status code: {status_code}"
                                elif status_code >= 500:
                                    return f"Error: Server error. The API endpoint '{self.base_url}' is experiencing issues. Status code: {status_code}"
                                else:
                                    return f"Error: HTTP error {status_code} when connecting to '{self.base_url}'. Please check your request and endpoint configuration."
                            else:
                                return f"Error: HTTP error when connecting to '{self.base_url}': {str(e)}"
                        except requests.exceptions.Timeout:
                            return f"Error: Request timeout. The server at '{self.base_url}' took too long to respond. Please try again or check your connection."
                        except requests.exceptions.ConnectionError as e:
                            return f"Error: Connection failed to '{self.base_url}'. Please check: 1) The server is running, 2) The URL is correct, 3) You have internet connectivity. Details: {str(e)}"
                        except Exception as e:
                            return f"Error processing response in tool iteration {iteration + 1}: {str(e)}"

                    # If we've exhausted all iterations
                    return f"Error: Reached maximum tool iteration limit ({max_tool_iterations}). The conversation may be stuck in a tool calling loop. Please rephrase your request or try a different approach."
                elif "tool_calls" in message and not self.tools_enabled:
                    # If tools are disabled but the model tries to call them, ignore and respond normally
                    content = message["content"]
                    self.add_to_history("assistant", content)
                    return content
                else:
                    content = message["content"]
                    self.add_to_history("assistant", content)
                    return content

        except requests.exceptions.HTTPError as e:
            if hasattr(e, 'response') and e.response is not None:
                status_code = e.response.status_code
                if status_code == 401:
                    return f"Error: Authentication failed. Please check your API key for endpoint '{self.base_url}'. Status code: {status_code}"
                elif status_code == 404:
                    return f"Error: API endpoint not found. Please verify the URL '{self.base_url}' is correct and the '/chat/completions' endpoint exists. Status code: {status_code}"
                elif status_code == 429:
                    return f"Error: Rate limit exceeded. Please try again later or reduce request frequency. Status code: {status_code}"
                elif status_code >= 500:
                    return f"Error: Server error. The API endpoint '{self.base_url}' is experiencing issues. Status code: {status_code}"
                else:
                    return f"Error: HTTP error {status_code} when connecting to '{self.base_url}'. Please check your request and endpoint configuration."
            else:
                return f"Error: HTTP error when connecting to '{self.base_url}': {str(e)}"
        except requests.exceptions.Timeout:
            return f"Error: Request timeout. The server at '{self.base_url}' took too long to respond. Please try again or check your connection."
        except requests.exceptions.ConnectionError as e:
            return f"Error: Connection failed to '{self.base_url}'. Please check: 1) The server is running, 2) The URL is correct, 3) You have internet connectivity. Details: {str(e)}"
        except Exception as e:
            return f"Error processing response: {str(e)}"

    def handle_streaming_response(self, response, stdscr=None, output_lines=None, update_display_func=None) -> str:
        """
        Handle streaming response from the LLM.

        Args:
            response: Streaming response object
            stdscr (any): Curses screen object for GUI mode (default: None)
            output_lines (list): Output lines list for GUI mode (default: None)
            update_display_func (callable): Display update function for GUI mode (default: None)

        Returns:
            str: Complete response text
        """
        full_response = ""

        # For GUI mode, ensure we have a proper output structure
        if stdscr and output_lines is not None:
            # Add initial empty assistant line if needed
            if not output_lines or output_lines[-1][0] != self.assistant_name:
                output_lines.append((self.assistant_name, ""))

        for line in response.iter_lines():
            if line:
                decoded_line = line.decode('utf-8')
                if decoded_line.startswith("data: "):
                    # Remove "data: " prefix
                    data_str = decoded_line[6:]
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk_data = json.loads(data_str)
                        if "choices" in chunk_data and len(chunk_data["choices"]) > 0:
                            delta = chunk_data["choices"][0].get("delta", {})
                            if "content" in delta:
                                content = delta["content"]
                                full_response += content
                                # Print content immediately as it arrives
                                if stdscr and output_lines is not None:
                                    # Append content to the last Assistant line
                                    if output_lines and output_lines[-1][0] == self.assistant_name:
                                        output_lines[-1] = (self.assistant_name, output_lines[-1][1] + content)
                                    else:
                                        output_lines.append((self.assistant_name, content))
                                    # Update display through the update_display function in main_curses
                                    if update_display_func:
                                        update_display_func(False)
                                    else:
                                        stdscr.refresh()  # Refresh the screen to show updates
                                else:
                                    print(content, end="", flush=True)

                    except json.JSONDecodeError:
                        # Skip invalid JSON lines
                        pass

        if not (stdscr and output_lines is not None):
            print()  # New line after streaming is complete
        self.add_to_history("assistant", full_response)
        return full_response

    def fetch_web(self, url: str) -> str:
        """
        Fetch and summarize web content from a given URL.

        This tool retrieves web page content with safety checks and length limitations.
        It validates URL schemes, checks content types, and truncates overly long content
        to prevent memory issues.

        Args:
            url (str): The web URL to fetch content from. Must start with http:// or https://

        Returns:
            str: Formatted string containing:
                 - Content from the URL with Content-Type header
                 - Warning if non-text content was retrieved
                 - Truncation notice if content exceeded maximum length
                 - Error message if fetching failed

        Raises:
            ValueError: If URL scheme is invalid (not http/https)
            requests.exceptions.RequestException: For network, HTTP, or timeout errors
        """
        try:
            # Validate URL scheme
            if not url.lower().startswith(('http://', 'https://')):
                return f"Error: Invalid URL scheme. Only HTTP and HTTPS URLs are allowed. Provided: {url}"

            response = requests.get(url, timeout=15, headers={
                'User-Agent': 'LLM-REPL/1.0'
            })
            response.raise_for_status()

            # Check content type
            content_type = response.headers.get('content-type', '').lower()
            if 'text' not in content_type and 'html' not in content_type:
                return f"Warning: URL {url} returned non-text content (type: {content_type}). Attempting to process anyway..."

            # Limit content length
            max_chars = 2000
            content = response.text[:max_chars]
            if len(response.text) > max_chars:
                content += f"\n\n[Content truncated at {max_chars} characters]"

            return f"Content from {url} (Content-Type: {content_type}):\n{content}"

        except requests.exceptions.HTTPError as e:
            if hasattr(e, 'response') and e.response is not None:
                status_code = e.response.status_code
                if status_code == 404:
                    return f"Error: URL not found (404). Please check if the URL is correct: {url}"
                elif status_code == 403:
                    return f"Error: Access forbidden (403). The server at {url} is blocking access."
                elif status_code >= 500:
                    return f"Error: Server error at {url}. The website is experiencing issues. Status: {status_code}"
                else:
                    return f"Error: HTTP error {status_code} when fetching {url}. Please check the URL and try again."
            else:
                return f"Error: HTTP error when fetching {url}: {str(e)}"
        except requests.exceptions.Timeout:
            return f"Error: Timeout when fetching {url}. The server took too long to respond (15s timeout)."
        except requests.exceptions.ConnectionError as e:
            return f"Error: Connection failed when fetching {url}. Please check: 1) The URL is correct, 2) You have internet connectivity, 3) The website is online. Details: {str(e)}"
        except Exception as e:
            return f"Error: Unexpected error when fetching {url}: {str(e)}"

    def get_date(self) -> str:
        """
        Get current date.

        Returns:
            str: Current date in YYYY-MM-DD format
        """
        return datetime.datetime.now().strftime("%Y-%m-%d")

    def get_time(self) -> str:
        """
        Get current time.

        Returns:
            str: Current time in HH:MM:SS format
        """
        return datetime.datetime.now().strftime("%H:%M:%S")

    def get_weather(self, location: str) -> str:
        """
        Get current weather information for a specified location using wttr.in service.

        This tool queries the wttr.in weather service to retrieve current weather conditions.
        It handles location validation, URL encoding, and provides helpful error messages
        for invalid or unsupported locations.

        Args:
            location (str): The location name to get weather for (e.g., "London", "New York, USA").
                           Location names should be specific for better results.
                           Maximum length: 100 characters.

        Returns:
            str: Formatted weather information including:
                 - Location name
                 - Current weather conditions
                 - Error messages for invalid locations or service issues

        Raises:
            ValueError: If location is empty or exceeds length limits
            requests.exceptions.RequestException: For network, HTTP, or timeout errors
        """
        try:
            # Validate location
            if not location or len(location.strip()) == 0:
                return "Error: Location cannot be empty. Please provide a valid location name."

            if len(location) > 100:
                return f"Error: Location name too long ({len(location)} characters). Maximum allowed is 100 characters."

            # Clean location for URL
            clean_location = location.strip().replace(' ', '+')

            response = requests.get(f"https://wttr.in/{clean_location}?format=3", timeout=10, headers={
                'User-Agent': 'LLM-REPL/1.0'
            })
            response.raise_for_status()

            weather_data = response.text.strip()

            # Check if we got a valid response
            if not weather_data or weather_data.lower().startswith('error'):
                return f"Error: Weather service could not find weather data for '{location}'. Please check: 1) Location name spelling, 2) Try a more specific location (city, country), 3) Location might not be supported by the weather service."

            return f"Weather for {location}:\n{weather_data}"

        except requests.exceptions.HTTPError as e:
            if hasattr(e, 'response') and e.response is not None:
                status_code = e.response.status_code
                if status_code == 404:
                    return f"Error: Location '{location}' not found by weather service. Please check the spelling or try a more specific location."
                elif status_code >= 500:
                    return f"Error: Weather service error. The weather service is currently experiencing issues. Please try again later."
                else:
                    return f"Error: HTTP error {status_code} when getting weather for '{location}'."
            else:
                return f"Error: HTTP error when getting weather for '{location}': {str(e)}"
        except requests.exceptions.Timeout:
            return f"Error: Timeout when getting weather for '{location}'. The weather service took too long to respond."
        except requests.exceptions.ConnectionError as e:
            return f"Error: Connection failed when getting weather for '{location}'. Please check your internet connectivity. Details: {str(e)}"
        except Exception as e:
            return f"Error: Unexpected error when getting weather for '{location}': {str(e)}"



def main_curses(stdscr, args):
    """
    Main function implementing the curses-based GUI interface for the LLM REPL.

    This function creates a terminal-based IRC-like interface with:
    - Color-coded messages (user, assistant, system)
    - Real-time scrolling and pagination
    - Interactive input with special key handling
    - Streaming response display with auto-scroll
    - Command processing and system status updates

    The interface consists of:
    - Title bar: Shows application name and model
    - Output window: Displays conversation with word-wrapping
    - Status bar: Shows user info and system status
    - Input line: Single-line input with command history

    Args:
        stdscr (curses.window): Curses screen object provided by curses.wrapper()
        args (ArgsNamespace): Command line arguments containing URL, model, stream settings, etc.

    Returns:
        None: Function runs until user exits or an error occurs
    """
    # Initialize colors
    curses.start_color()
    curses.init_pair(1, curses.COLOR_GREEN, curses.COLOR_BLACK)  # User messages
    curses.init_pair(2, curses.COLOR_CYAN, curses.COLOR_BLACK)   # Assistant messages
    curses.init_pair(3, curses.COLOR_YELLOW, curses.COLOR_BLACK) # System messages
    curses.init_pair(4, curses.COLOR_WHITE, curses.COLOR_BLUE)   # Title/status bar

    # Get screen dimensions
    height, width = stdscr.getmaxyx()

    # Create windows
    title_win = curses.newwin(1, width, 0, 0)
    output_height = height - 3
    output_win = curses.newwin(output_height, width, 1, 0)
    output_win.scrollok(True)
    status_win = curses.newwin(1, width, height - 2, 0)
    input_win = curses.newwin(1, width, height - 1, 0)

    # Show cursor
    curses.curs_set(1)

    # Initialize client
    client = LLMClient(args.url, args.model, args.key, args.system, args.context, args.stream, args.tools)

    # Output lines: (speaker, text)
    output_lines = []

    # Add welcome message
    output_lines.append(("System", f"Connected to {args.url} using model {args.model}"))
    if args.stream:
        output_lines.append(("System", "Streaming enabled"))
    if args.tools:
        output_lines.append(("System", "Tools enabled"))
    output_lines.append(("System", "Type '/exit' or '/quit' to end the session"))
    output_lines.append(("System", "Use /help to show available commands"))
    output_lines.append(("System", "Use Page Up/Page Down to scroll"))

    def split_at_word_boundaries(text, width, first_prefix = "", continuation_prefix = ""):
        """
        Split text at word boundaries to fit within specified width.

        This function handles text wrapping while preserving existing line breaks
        and applying appropriate prefixes to first and continuation lines.

        Args:
            text (str): Text to split
            width (int): Maximum width for each line
            first_prefix (str): Prefix for the first line (default: "")
            continuation_prefix (str): Prefix for continuation lines (default: "")

        Returns:
            list: List of wrapped lines with appropriate prefixes
        """
        lines = []
        prefix = first_prefix
        wrap_width = width - len(prefix)
        # Handle existing line breaks first
        for line in text.split('\n'):
            # Continue wrapping the line until it fits within the width
            while len(line) > wrap_width:
                # Try to split at word boundary (last space before wrap_width)
                split_pos = line.rfind(' ', 0, wrap_width)
                if split_pos == -1:
                    # No word boundary found, split at character boundary
                    split_pos = wrap_width
                # Add the wrapped line with current prefix
                lines.append(f"{prefix}{line[:split_pos]}")
                # Switch to continuation prefix for subsequent lines
                prefix = continuation_prefix
                # Process the remaining part of the line
                line = line[split_pos:].lstrip()
            # Add the final part of the line (or the whole line if it fits)
            lines.append(f"{prefix}{line}")
            # Switch to continuation prefix for subsequent lines
            prefix = continuation_prefix
        return lines

    # Persistent variable to track total display lines across function calls
    _previous_total_lines = 0
    
    def update_display(full_refresh=True):
        """
        Update the curses output window with the latest conversation content.

        This function handles the complex task of:
        - Calculating word-wrapped display lines from conversation history
        - Managing scroll position and pagination
        - Applying color coding based on speaker type
        - Optimizing updates for streaming responses
        - Auto-scrolling when text reaches the bottom (for streaming)

        The display shows recent messages at the bottom with older messages scrolled up.
        It supports word-wrapping long messages while maintaining speaker prefixes.

        Args:
            full_refresh (bool): If True, redraw the entire output window from scratch.
                               If False, only update the last line (optimization for streaming).
                               Defaults to True for initial display and after scroll events.

        Returns:
            None: Modifies the curses output window in place

        Note:
            When streaming is enabled, this function is called frequently with full_refresh=False
            to update just the latest line, and with full_refresh=True when auto-scrolling occurs.
        """
        # Use global scroll_pos variable
        global scroll_pos

        if full_refresh:
            # Full refresh: clear and redraw everything
            output_win.clear()

            # First, calculate the total number of display lines needed
            total_display_lines = 0
            display_lines = []  # List of (line, color) tuples

            prev_speaker = None
            for speaker, text in output_lines:
                # Determine color based on speaker
                if speaker == client.user_name:
                    color = curses.color_pair(1)  # Green
                elif speaker == client.assistant_name:
                    color = curses.color_pair(2)  # Cyan
                else:  # System messages
                    color = curses.color_pair(3)  # Yellow

                # Create prefix for first line and continuation prefix for subsequent lines
                speaker_prefix = f"{speaker}: "
                cont_prefix = " " * len(speaker_prefix)

                # Split text into wrapped lines
                wrapped_lines = split_at_word_boundaries(f"{text}", width - 2, speaker_prefix, cont_prefix)

                # Add wrapped lines to display lines with their color
                for line in wrapped_lines:
                    display_lines.append((line, color))
                    total_display_lines += 1

            # Update persistent tracking variable
            nonlocal _previous_total_lines
            _previous_total_lines = total_display_lines

            # Calculate which display lines to show based on scroll position
            # scroll_pos = 0 means scrolled to bottom (showing most recent messages)
            # scroll_pos < 0 means scrolled up (showing older messages)
            # start_line is the index of the first line to display
            start_line = max(0, total_display_lines - output_height + scroll_pos)
            # end_line is the index after the last line to display
            end_line = min(start_line + output_height, total_display_lines)

            # Display the calculated lines
            y = 0
            for i in range(start_line, end_line):
                if i >= len(display_lines):
                    break

                line, color = display_lines[i]
                if y < output_height:
                    try:
                        output_win.addstr(y, 0, line, color)
                        y += 1
                    except curses.error:
                        pass  # Ignore if we go off screen

            output_win.refresh()
        else:
            # Incremental update: only update the last line
            if not output_lines:
                return

            # Get the last message
            last_speaker, last_text = output_lines[-1]

            # Determine color based on speaker
            if last_speaker == client.user_name:
                color = curses.color_pair(1)  # Green
            elif last_speaker == client.assistant_name:
                color = curses.color_pair(2)  # Cyan
            else:  # System messages
                color = curses.color_pair(3)  # Yellow

            # Calculate the position of the last line in the display
            total_display_lines = 0
            display_lines = []

            for speaker, text in output_lines:
                # Determine color based on speaker
                if speaker == client.user_name:
                    line_color = curses.color_pair(1)  # Green
                elif speaker == client.assistant_name:
                    line_color = curses.color_pair(2)  # Cyan
                else:  # System messages
                    line_color = curses.color_pair(3)  # Yellow

                # Create prefix for first line and continuation prefix for subsequent lines
                speaker_prefix = f"{speaker}: "
                cont_prefix = " " * len(speaker_prefix)

                # Split text into wrapped lines
                wrapped_lines = split_at_word_boundaries(f"{text}", width - 2, speaker_prefix, cont_prefix)

                # Add wrapped lines to display lines with their color
                for line in wrapped_lines:
                    display_lines.append((line, line_color))
                    total_display_lines += 1

            # Calculate which display lines to show based on scroll position
            start_line = max(0, total_display_lines - output_height + scroll_pos)
            end_line = min(start_line + output_height, total_display_lines)
            
            # DEBUG
            title_win.addstr(0, 70, f"{total_display_lines},{start_line},{end_line}")
            title_win.refresh()

            # Check if the last line is visible
            if total_display_lines - 1 >= start_line and total_display_lines - 1 <= end_line:

                # DEBUG
                #title_win.addstr(0, 0, wrapped_lines[-1])
                #title_win.refresh()

                # Calculate the y position of the last line
                y_pos = total_display_lines - 1 - start_line

                # Only scroll if the last line is at the bottom AND total_display_lines has increased
                lines_increased = total_display_lines > _previous_total_lines
                if y_pos >= output_height - 1 and lines_increased:
                    # Scroll the window up by 1 line to make space
                    output_win.scroll()
                    # Adjust scroll position to maintain view
                    #scroll_pos -= 1
                    y_pos = output_height - 1  # Last visible line

                # Update persistent tracking variable
                _previous_total_lines = total_display_lines

                # Clear and redraw just the last line
                try:
                    output_win.move(y_pos, 0)
                    output_win.clrtoeol()
                    ## Get the last wrapped line of the last message
                    #last_speaker, last_text = output_lines[-1]
                    #speaker_prefix = f"{last_speaker}: "
                    #cont_prefix = " " * len(speaker_prefix)
                    #wrapped_lines = split_at_word_boundaries(f"{text}", width - 2, speaker_prefix, cont_prefix)

                    if wrapped_lines:
                        last_line = wrapped_lines[-1]
                        output_win.addstr(y_pos, 0, last_line, color)
                        output_win.refresh()
                except curses.error:
                    # If there's an error, do a full refresh
                    update_display(full_refresh=True)
            else:
                # Update tracking variable even when last line is not visible
                _previous_total_lines = total_display_lines

    def update_title():
        """Update the title bar"""
        title_win.clear()
        title_text = f" LLM REPL - {client.assistant_name} "
        # Ensure the text fits within the window
        if len(title_text) < width:
            # Pad the title text to fill the entire width
            padded_title = title_text.ljust(width)
        else:
            # Truncate if too long
            padded_title = title_text[:width]
        try:
            title_win.addstr(0, 0, padded_title, curses.color_pair(4))
        except curses.error:
            # Fallback if addstr fails
            pass
        title_win.refresh()

    def update_status(status_text=""):
        """Update the status bar"""
        status_win.clear()
        if status_text:
            status_line = f" {status_text} "
        else:
            status_line = f" User: {client.user_name} | Model: {client.model} | Stream: {'ON' if args.stream else 'OFF'} | Tools: {'ON' if args.tools else 'OFF'} "
        # Ensure the text fits within the window
        if len(status_line) < width:
            # Pad the status text to fill the entire width
            padded_status = status_line.ljust(width)
        else:
            # Truncate if too long
            padded_status = status_line[:width]
        try:
            status_win.addstr(0, 0, padded_status, curses.color_pair(4))
        except curses.error:
            # Fallback if addstr fails
            pass
        status_win.refresh()

    # Initial display
    update_title()
    update_status()
    update_display()

    # Main loop
    while True:
        # Get input
        input_win.clear()
        input_win.addstr(0, 0, "> ")
        input_win.refresh()

        # Use curses to get input character by character to handle special keys
        curses.curs_set(1)
        curses.echo()

        user_input = ""
        cursor_pos = 2  # Position after "> "

        while True:
            # Get single character
            ch = input_win.getch()

            # Handle special keys
            if ch == curses.KEY_UP or ch == 259:  # Up arrow
                if scroll_pos > -(len(output_lines) - output_height):
                    scroll_pos -= 1
                    update_display()
                input_win.move(0, cursor_pos)  # Keep cursor in input field
                input_win.refresh()
                continue
            elif ch == curses.KEY_DOWN or ch == 258:  # Down arrow
                if scroll_pos < 0:
                    scroll_pos += 1
                    update_display()
                input_win.move(0, cursor_pos)  # Keep cursor in input field
                input_win.refresh()
                continue
            elif ch == curses.KEY_NPAGE or ch == 338:  # Page Down
                scroll_pos = min(0, scroll_pos + 1)
                update_display()
                input_win.move(0, cursor_pos)  # Keep cursor in input field
                input_win.refresh()
                continue
            elif ch == curses.KEY_PPAGE or ch == 339:  # Page Up
                scroll_pos = max(-(len(output_lines) - output_height), scroll_pos - 1)
                update_display()
                input_win.move(0, cursor_pos)  # Keep cursor in input field
                input_win.refresh()
                continue
            elif ch == ord('\n') or ch == ord('\r'):  # Enter key
                break
            elif ch == 127 or ch == curses.KEY_BACKSPACE:  # Backspace
                if len(user_input) > 0 and cursor_pos > 2:
                    user_input = user_input[:-1]
                    cursor_pos -= 1
                    # Redraw input line
                    input_win.move(0, 2)
                    input_win.clrtoeol()
                    input_win.addstr(0, 0, f"> {user_input}")
                    input_win.move(0, cursor_pos)
                    input_win.refresh()
                input_win.move(0, cursor_pos)
                input_win.refresh()
                continue
            elif ch >= 32 and ch <= 126:  # Printable characters
                user_input += chr(ch)
                cursor_pos += 1
                input_win.addstr(0, cursor_pos - 1, chr(ch))
                input_win.move(0, cursor_pos)
                input_win.refresh()
                continue
            else:
                # Ignore other special keys
                input_win.move(0, cursor_pos)
                input_win.refresh()
                continue

        curses.noecho()

        # Clear input area immediately
        input_win.clear()
        input_win.refresh()

        # Process input
        if not user_input:
            continue

        # Handle commands
        if user_input.startswith("/"):
            # Handle commands and display output
            result = client.handle_command(user_input)
            # Check if it's an exit command
            if result == "EXIT_COMMAND":
                output_lines.append(("System", "Goodbye!"))
                update_display()
                update_status("Goodbye!")
                input_win.getch()  # Wait for keypress before exit
                break
            output_lines.append(("System", result))
            # Reset scroll to bottom when new message is added
            scroll_pos = 0
            update_display()
            update_status()  # Update status in case settings changed
            # Clear typing indicator
            input_win.clear()
            input_win.addstr(0, 0, "> ")
            input_win.refresh()
        else:
            # Add user input to output and redisplay
            output_lines.append((client.user_name, user_input))
            # Reset scroll to bottom when new message is added
            scroll_pos = 0
            update_display()

            # Show "Assistant is typing..." indicator
            update_status(f"{client.assistant_name} is typing...")
            input_win.refresh()

            # Get response from LLM
            if args.stream:
                try:
                    response = client.chat_completion(user_input, stdscr=output_win, output_lines=output_lines, update_display=update_display)
                except requests.exceptions.RequestException as e:
                    error_msg = f"Error connecting to LLM: {str(e)}"
                    output_lines.append(("System", error_msg))
                    update_display()
                except Exception as e:
                    error_msg = f"Error processing response: {str(e)}"
                    output_lines.append(("System", error_msg))
                    update_display()
            else:
                response = client.chat_completion(user_input)
                # For streaming, the response is already handled in handle_streaming_response
                if response:
                    output_lines.append((client.assistant_name, response))
                    # Reset scroll to bottom when new message is added
                    scroll_pos = 0
                    update_display()
                else:
                    output_lines.append((client.assistant_name, ""))
                    # Reset scroll to bottom when new message is added
                    scroll_pos = 0
                    update_display()
            # Clear typing indicator (moved after processing)
            update_status()
            input_win.clear()
            input_win.addstr(0, 0, "> ")
            input_win.refresh()


def main_terminal(args):
    """
    Main function implementing the simple terminal-based interface for the LLM REPL.

    This function provides a straightforward command-line interface with:
    - Plain text input/output
    - Support for all LLM features including streaming and tools
    - Command processing for system commands
    - Keyboard interrupt handling for clean exit

    The interface is line-based with no curses dependencies, making it suitable
    for environments where GUI capabilities are limited or not desired.

    Args:
        args (ArgsNamespace): Command line arguments containing URL, model, stream settings, etc.

    Returns:
        None: Function runs until user exits with /exit, /quit, or Ctrl+C
    """
    # Original terminal interface
    client = LLMClient(args.url, args.model, args.key, args.system, args.context, args.stream, args.tools)

    if args.key:
        print(f"LLM Client connected to {args.url} using model {args.model} with API key")
    else:
        print(f"LLM Client connected to {args.url} using model {args.model}")
    if args.stream:
        print("Streaming enabled")
    if args.tools:
        print("Tools enabled")
    print(f"User: {client.user_name}")
    print(f"Assistant: {client.assistant_name}")
    print("Type '/exit' or '/quit' to end the session")
    print("Use /help to show available commands")

    while True:
        try:
            # Get user input
            user_input = input(f"\n{client.user_name}: ").strip()
            # Skip empty input
            if not user_input:
                continue

            # Handle system commands directly
            if user_input.startswith("/"):
                result = client.handle_command(user_input)
                # Check if it's an exit command
                if result == "EXIT_COMMAND":
                    print("Goodbye!")
                    break
                print(result)
                continue

            # Get response from LLM
            response = client.chat_completion(user_input)
            # FIXME: the name is not printed for streaming mode
            # Only print assistant name prefix and response for non-system commands
            # Skip printing if streaming is enabled (already printed)
            if response and not args.stream:
                print(f"\n{client.assistant_name}: ", end="")
                print(response)
            elif not response and not args.stream:
                print(f"\n{client.assistant_name}: ", end="")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            print("\nGoodbye!")
            break


def read_config_file(config_path: str = None) -> Dict[str, Any]:
    """
    Read configuration from INI file.

    Args:
        config_path (str): Path to config file (default: None, will search for default locations)

    Returns:
        Dict[str, Any]: Configuration dictionary
    """
    config = {}

    # If no config path specified, search for default locations
    if config_path is None:
        # Search in order: current directory, home directory
        home_dir = os.path.expanduser("~")
        config_paths = [
            "llm_repl.ini",  # Current directory
            os.path.join(home_dir, ".llm_repl.ini"),  # Home directory
            os.path.join(home_dir, ".config", "llm_repl.ini"),  # Home config directory
        ]

        for path in config_paths:
            if os.path.isfile(path):
                config_path = path
                break

    if config_path and os.path.isfile(config_path):
        try:
            parser = configparser.ConfigParser()
            parser.read(config_path)

            # Read server settings
            if parser.has_section('server'):
                if parser.has_option('server', 'url'):
                    config['url'] = parser.get('server', 'url')

            # Read model settings
            if parser.has_section('model'):
                if parser.has_option('model', 'model'):
                    config['model'] = parser.get('model', 'model')

            # Read authentication settings
            if parser.has_section('authentication'):
                if parser.has_option('authentication', 'api_key'):
                    api_key = parser.get('authentication', 'api_key')
                    if api_key and api_key.strip():  # Only use non-empty API keys
                        config['key'] = api_key.strip()

            # Read defaults
            if parser.has_section('defaults'):
                if parser.has_option('defaults', 'system'):
                    config['system'] = parser.get('defaults', 'system')
                if parser.has_option('defaults', 'context'):
                    try:
                        config['context'] = parser.getint('defaults', 'context')
                    except ValueError:
                        pass  # Keep default if invalid
                if parser.has_option('defaults', 'stream'):
                    config['stream'] = parser.getboolean('defaults', 'stream')
                if parser.has_option('defaults', 'tools'):
                    config['tools'] = parser.getboolean('defaults', 'tools')

            return config

        except configparser.Error as e:
            print(f"Warning: Error parsing config file {config_path}: {e}", file=sys.stderr)
            return {}
        except Exception as e:
            print(f"Warning: Error reading config file {config_path}: {e}", file=sys.stderr)
            return {}

    return {}


def main():
    """Main entry point for the LLM REPL client."""
    # Read configuration file (will use default locations if no --config specified)
    config = read_config_file()

    parser = argparse.ArgumentParser(
        description="REPL LLM Client",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Configuration File Support:
  You can create a configuration file to store default settings.
  The client will search for config files in this order:
  1. llm_repl.ini (current directory)
  2. ~/.llm_repl.ini (home directory)
  3. ~/.config/llm_repl.ini (home config directory)

  Command line arguments override config file settings.

  Example config file format:

  [server]
  url = http://localhost:11434

  [model]
  model = llama3

  [authentication]
  api_key = your_api_key_here

  [defaults]
  system = You are a helpful assistant.
  context = 5
  stream = false
  tools = false
        """
    )
    parser.add_argument("--config", help="Path to configuration file")
    parser.add_argument("--url", help="Base URL for the LLM API")
    parser.add_argument("--model", help="Model name to use")
    parser.add_argument("--key", default="", help="API key for authentication")
    parser.add_argument("--system", default="", help="System prompt")
    parser.add_argument("--context", type=int, default=5, help="Context size (default: 5)")
    parser.add_argument("--stream", action="store_true", help="Enable streaming response")
    parser.add_argument("--tools", action="store_true", help="Enable tool usage")
    parser.add_argument("--gui", action="store_true", help="Use curses-based GUI interface")

    args = parser.parse_args()

    # Read config file if specified
    if args.config:
        config = read_config_file(args.config)

    # Merge config file settings with command line arguments
    # Command line arguments take precedence
    final_args = {}

    # Use config file values as defaults, override with command line arguments
    final_args['url'] = args.url or config.get('url', '')
    final_args['model'] = args.model or config.get('model', '')
    final_args['key'] = args.key or config.get('key', '')
    final_args['system'] = args.system or config.get('system', '')
    final_args['context'] = args.context if args.context != 5 or 'context' not in config else config['context']
    final_args['stream'] = args.stream or config.get('stream', False)
    final_args['tools'] = args.tools or config.get('tools', False)
    final_args['gui'] = args.gui

    # Validate required arguments
    if not final_args['url']:
        print("Error: URL is required. Specify --url or configure it in a config file.", file=sys.stderr)
        sys.exit(1)

    if not final_args['model']:
        print("Error: Model is required. Specify --model or configure it in a config file.", file=sys.stderr)
        sys.exit(1)

    # Convert stream and tools to proper types
    final_args['stream'] = bool(final_args['stream'])
    final_args['tools'] = bool(final_args['tools'])

    # Create args namespace for compatibility with existing functions
    class ArgsNamespace:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    final_args_obj = ArgsNamespace(**final_args)

    if args.config or config:
        print(f"Loaded configuration from {args.config if args.config else 'default location'}")
        if config:
            print("Configuration settings:")
            for section in ['server', 'model', 'authentication', 'defaults']:
                section_config = {}
                if section == 'server':
                    section_config = {'url': config.get('url', 'Not set')}
                elif section == 'model':
                    section_config = {'model': config.get('model', 'Not set')}
                elif section == 'authentication':
                    api_key = config.get('key', '')
                    section_config = {'api_key': f"{'*' * 8}" if api_key else 'Not set'}
                elif section == 'defaults':
                    section_config = {
                        'system': config.get('system', 'Not set'),
                        'context': str(config.get('context', 'Not set')),
                        'stream': str(config.get('stream', 'Not set')),
                        'tools': str(config.get('tools', 'Not set'))
                    }

                print(f"  [{section}]")
                for key, value in section_config.items():
                    print(f"    {key} = {value}")

    if final_args['gui']:
        # Use curses interface
        curses.wrapper(main_curses, final_args_obj)
    else:
        # Use terminal interface
        main_terminal(final_args_obj)


if __name__ == "__main__":
    main()
