
import requests
import json

from memory_manager import load_memory

OLLAMA_URL = "http://localhost:11434/api/chat"


def extract_memory(user_message):
    existing_keys = json.dumps(list(load_memory().keys()))

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "qwen2.5:3b",
            "messages": [
                {
                    "role": "system",
                    "content": f"""
You are a personal-memory extraction engine. Classify the user's latest message
and return exactly one memory action as valid JSON, with no other text.

Actions:
- remember: Save a clear, durable personal fact, interest, or preference. The
  user does not need to say "remember". Also use this for explicit save requests.
- update: Change a stored fact only when the user explicitly asks to change or
  update saved memory.
- delete: Forget a stored fact only when the user explicitly asks to forget or
  delete it.
- none: There is no durable personal fact or explicit memory command.

Treat enduring likes and interests, preferences, skills, residence, and other
stable personal facts as remember-worthy. Do not save temporary activities,
one-time states, passing events, or general questions. A plain statement of a
durable fact is always remember, even if it may replace a saved value; the
controller will ask the user to confirm replacement. Do not label a fact as
update unless the user explicitly asks to change saved memory. For example:
- "I love playing cricket" -> remember, key "hobby", value "playing cricket"
- "My favourite programming language is Java" -> remember,
  key "favorite_programming_language", value "Java"
- "I live in Chennai" -> remember, key "residence", value "Chennai"
- "I'm eating lunch" -> none
- "What is Python?" -> none
- "Remember that my favorite editor is VS Code" -> remember,
  key "favorite_editor", value "VS Code"
- "Change my saved residence to Chennai" -> update the matching existing
  residence key, value "Chennai"
- "Forget my favorite editor" -> delete the matching existing key, value null

For update and delete, prefer the exact matching key from the user's existing
memory keys when one clearly describes the target. Otherwise use a descriptive
key for the explicitly named target; do not guess which fact they mean.
Existing memory keys: {existing_keys}

Return exactly three JSON fields, using this format for a remember or update:
{{"action": "remember", "key": "descriptive_key", "value": "information"}}
For delete, use a null value. For none, use null for both key and value, e.g.:
{{"action": "none", "key": null, "value": null}}

Keys must be descriptive lowercase snake_case identifiers. Values must retain
the user's original wording and capitalization; do not translate, normalize,
or convert values to snake_case. For example, keep "VS Code" exactly as written.
Extract only information the user actually stated; never infer or invent facts.
Use a concise value that preserves the exact stated fact or preference.
For delete and none, set value to null. For none, set key and value to null.
For remember and update, key and value must be strings. Return JSON only.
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
