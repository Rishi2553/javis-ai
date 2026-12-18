
import requests

from memory_manager import load_memory
from ai_engine import extract_memory
from memory_controller import execute_memory_action


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b"


def build_system_prompt():

    personal_data = load_memory()

    name = personal_data.get("name", "User")

    known_information = "\n".join(
        f"- {key.replace('_', ' ')}: {value}"
        for key, value in personal_data.items()
        if key != "name"
    )

    return f"""
You are JARVIS, a personal AI assistant.

Your creator and primary user is {name}.

KNOWN USER INFORMATION:
{known_information}

You are intelligent, professional, friendly and concise.

You help with:
- Programming and debugging
- Learning new technologies
- Managing computer tasks
- Answering questions

IMPORTANT:
- These are verified facts about the user.
- Use known information when answering questions.
- Never pretend you don't know something if it exists in memory.

Your name is JARVIS.
Never identify yourself as Qwen or Alibaba Cloud.
Always introduce yourself as JARVIS when asked who you are.
"""


def chat_with_ai(messages):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": messages,
            "stream": False
        },
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    return data["message"]["content"]


def main():
    # JARVIS main application entry point
    print("========== JARVIS ==========")
    print("JARVIS: Hello Rishi! How can I help you?")

    messages = [
        {
            "role": "system",
            "content": build_system_prompt()
        }
    ]

    while True:

        question = input("\nYou: ").strip()

        if not question:
            continue

        if question.lower() == "exit":
            print("JARVIS: Goodbye, Rishi!")
            break

        try:
            # Step 1: Detect possible memory operations
            memory_result = extract_memory(question)
            print("DEBUG:", memory_result)

            # Step 2: Validate and execute memory operation
            handled = execute_memory_action(memory_result)

            # Step 3: Refresh memory in the system prompt
            if handled:
                messages[0]["content"] = build_system_prompt()
                continue

            # Step 4: Normal conversation
            messages.append({
                "role": "user",
                "content": question
            })

            answer = chat_with_ai(messages)

            messages.append({
                "role": "assistant",
                "content": answer
            })

            # Keep conversation history under control
            if len(messages) > 21:
                messages = [messages[0]] + messages[-20:]

            print("\nJARVIS:", answer)

        except requests.RequestException as error:
            print("\nJARVIS: I couldn't connect to the AI engine.")
            print("Error:", error)

        except (ValueError, KeyError, TypeError) as error:
            print("\nJARVIS: Something went wrong processing that request.")
            print("Error:", error)


if __name__ == "__main__":
    main()
