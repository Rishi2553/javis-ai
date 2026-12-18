
import requests
import json

OLLAMA_URL = "http://localhost:11434/api/chat"


def extract_memory(user_message):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "qwen2.5:3b",
            "messages": [
                {
                    "role": "system",
                    "content": """
You are a memory extraction engine.

Analyze the user's message and identify memory operations.

Return ONLY valid JSON.

Supported actions:
- remember: User wants to save information.
- update: User wants to change existing information.
- delete: User wants to forget information.
- none: No memory operation requested.

JSON format:
{
    "action": "remember",
    "key": "descriptive_key",
    "value": "information"
}

Rules:
- Generate descriptive snake_case keys.
- Preserve the original wording and capitalization of values.
- Never convert values into snake_case.
- Example: "VS Code" must remain "VS Code", not "vs_code".
- Never invent information.
- For delete, value should be null.
- For none, key and value should be null.
- Only identify an operation when the user's intent is clear.
"""
                },
                {
                    "role": "user",
                    "content": user_message
                }
            ],
            "stream": False,
            "format": "json"
        }
    )

    response.raise_for_status()

    result = response.json()

    return json.loads(result["message"]["content"])
