
if __name__ == "__main__":
    import json
    import requests

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5:3b",
            "messages": [
                {
                    "role": "system",
                    "content": """
                    Extract personal information from the user.

                    Return ONLY valid JSON.

                    Format:
                    {
                        "action": "remember",
                        "key": "descriptive_key",
                        "value": "extracted_value"
                    }
                    """
                },
                {
                    "role": "user",
                    "content": "Remember that my favorite editor is VS Code"
                }
            ],
            "stream": False,
            "format": "json"
        }
    )

    data = response.json()
    result = json.loads(data["message"]["content"])

    print(result)
    print("Key:", result["key"])
    print("Value:", result["value"])
