#!/usr/bin/env python3
"""
REPL LLM Client based on OpenAI protocol with tool support
"""

import argparse
import json
import requests
import sys
import datetime
from typing import List, Dict, Any


class LLMClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", system_prompt: str = "", context_size: int = 5):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.context_size = min(context_size, 10)
        self.conversation_history: List[Dict[str, str]] = []
        
        # Define available tools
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

    def add_to_history(self, role: str, content: str):
        """Add a message to conversation history"""
        self.conversation_history.append({"role": role, "content": content})
        # Keep only the last N messages
        if len(self.conversation_history) > self.context_size * 2:
            self.conversation_history = self.conversation_history[-(self.context_size * 2):]

    def get_messages(self) -> List[Dict[str, str]]:
        """Get messages with system prompt"""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self.conversation_history)
        return messages

    def chat_completion(self, user_input: str) -> str:
        """Get completion from LLM"""
        self.add_to_history("user", user_input)
        
        payload = {
            "model": self.model,
            "messages": self.get_messages(),
            "tools": self.tool_definitions,
            "tool_choice": "auto"
        }
        
        try:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
                
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            data = response.json()
            
            choice = data["choices"][0]
            message = choice["message"]
            
            # Check if the model wants to call a tool
            if "tool_calls" in message:
                tool_calls = message["tool_calls"]
                # Add the assistant's response to history
                self.add_to_history("assistant", message["content"] if message["content"] else "")
                
                # Process tool calls
                for tool_call in tool_calls:
                    function_name = tool_call["function"]["name"]
                    function_args = json.loads(tool_call["function"]["arguments"])
                    
                    if function_name in self.tools:
                        try:
                            result = self.tools[function_name](**function_args)
                            # Add tool response to history
                            self.add_to_history("tool", f"Tool {function_name} result: {result}")
                        except Exception as e:
                            error_msg = f"Error calling {function_name}: {str(e)}"
                            self.add_to_history("tool", error_msg)
                
                # Get final response after tool calls
                return self.chat_completion("Please provide a final response based on the tool results.")
            else:
                content = message["content"]
                self.add_to_history("assistant", content)
                return content
                
        except requests.exceptions.RequestException as e:
            return f"Error connecting to LLM: {str(e)}"
        except Exception as e:
            return f"Error processing response: {str(e)}"

    def fetch_web(self, url: str) -> str:
        """Fetch content from a URL"""
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            return f"Content from {url} (first 500 chars): {response.text[:500]}..."
        except Exception as e:
            return f"Error fetching {url}: {str(e)}"

    def get_date(self) -> str:
        """Get current date"""
        return datetime.datetime.now().strftime("%Y-%m-%d")

    def get_time(self) -> str:
        """Get current time"""
        return datetime.datetime.now().strftime("%H:%M:%S")

    def get_weather(self, location: str) -> str:
        """Get weather for a location using wttr.in"""
        try:
            response = requests.get(f"https://wttr.in/{location}?format=3", timeout=10)
            response.raise_for_status()
            return response.text.strip()
        except Exception as e:
            return f"Error getting weather for {location}: {str(e)}"


def main():
    parser = argparse.ArgumentParser(description="REPL LLM Client")
    parser.add_argument("--url", required=True, help="Base URL for the LLM API")
    parser.add_argument("--model", required=True, help="Model name to use")
    parser.add_argument("--key", default="", help="API key for authentication")
    parser.add_argument("--system", default="", help="System prompt")
    parser.add_argument("--context", type=int, default=5, help="Context size (default: 5)")
    
    args = parser.parse_args()
    
    client = LLMClient(args.url, args.model, args.key, args.system, args.context)
    
    if args.key:
        print(f"LLM Client connected to {args.url} using model {args.model} with API key")
    else:
        print(f"LLM Client connected to {args.url} using model {args.model}")
    print("Type 'exit' or 'quit' to end the session")
    print("-" * 50)
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
                
            print("\nAssistant: ", end="")
            response = client.chat_completion(user_input)
            print(response)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
