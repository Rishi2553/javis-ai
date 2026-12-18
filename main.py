
import sqlite3
import requests

from memory_manager import load_memory
from ai_engine import extract_memory, summarize_conversation
from conversation_manager import ConversationManager
from context_manager import (
    build_context_messages,
    estimate_messages_tokens,
    fit_recent_history,
    fit_recent_history_by_bytes,
    get_summarizable_messages
)
from llm_config import CONFIG
from memory_controller import execute_memory_action


MAX_CONVERSATION_TITLE_LENGTH = 50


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
        CONFIG.ollama_url,
        json={
            "model": CONFIG.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": CONFIG.temperature_for("conversation"),
                "num_ctx": CONFIG.runtime_context_tokens,
                "num_predict": CONFIG.response_reserve_tokens
            }
        },
        timeout=CONFIG.request_timeout_seconds
    )

    response.raise_for_status()

    data = response.json()

    return data["message"]["content"]


def _conversation_title(message):
    title = " ".join(message.split())
    if len(title) <= MAX_CONVERSATION_TITLE_LENGTH:
        return title

    shortened = title[:MAX_CONVERSATION_TITLE_LENGTH - 3].rsplit(" ", 1)[0]
    if not shortened:
        shortened = title[:MAX_CONVERSATION_TITLE_LENGTH - 3]
    return shortened.rstrip() + "..."


def _messages_after_summary(messages, summary_state):
    summarized_through = (
        summary_state["summarized_through_message_id"]
        if summary_state else 0
    )
    return [
        message for message in messages
        if message["id"] > summarized_through
    ]


def _maybe_update_summary(conversation_manager, system_prompt, stored_messages):
    summary_state = conversation_manager.get_active_summary()
    summary = summary_state["summary"] if summary_state else ""
    recent_messages = _messages_after_summary(stored_messages, summary_state)

    try:
        estimated_tokens = estimate_messages_tokens(
            build_context_messages(system_prompt, summary, recent_messages)
        )
    except (KeyError, TypeError, UnicodeError) as error:
        print(
            "JARVIS: Token estimation failed; continuing without "
            f"summarization. Error: {error}"
        )
        return summary_state

    if estimated_tokens < CONFIG.summarization_threshold_tokens:
        return summary_state

    messages_to_summarize = get_summarizable_messages(
        stored_messages,
        (
            summary_state["summarized_through_message_id"]
            if summary_state else 0
        )
    )
    if not messages_to_summarize:
        return summary_state

    try:
        updated_summary = summarize_conversation(
            summary, messages_to_summarize
        )
        conversation_manager.save_active_summary(
            updated_summary, messages_to_summarize[-1]["id"]
        )
        return conversation_manager.get_active_summary()
    except (
        requests.RequestException,
        ValueError,
        TypeError,
        KeyError,
        sqlite3.Error
    ) as error:
        print(
            "JARVIS: Conversation summarization failed; continuing with "
            f"the existing history. Error: {error}"
        )
        return summary_state


def _prepare_request_messages(system_prompt, summary_state, stored_messages):
    summary = summary_state["summary"] if summary_state else ""
    recent_messages = _messages_after_summary(stored_messages, summary_state)

    try:
        messages = fit_recent_history(
            system_prompt,
            summary,
            recent_messages,
            CONFIG.prompt_budget_tokens
        )
    except (KeyError, TypeError, UnicodeError) as error:
        print(
            "JARVIS: Token estimation failed; fitting recent history with "
            f"a UTF-8 byte limit. Error: {error}"
        )
        messages = fit_recent_history_by_bytes(
            system_prompt,
            summary,
            recent_messages,
            CONFIG.prompt_budget_tokens
        )

    try:
        estimated_tokens = estimate_messages_tokens(messages)
    except (KeyError, TypeError, UnicodeError) as error:
        raise ValueError(
            "Unable to validate the prepared request against the configured "
            "prompt budget; it was not sent to Ollama."
        ) from error

    if estimated_tokens > CONFIG.prompt_budget_tokens:
        raise ValueError(
            "The prepared request exceeds the configured prompt budget; "
            "it was not sent to Ollama."
        )
    return messages


def main():
    # JARVIS main application entry point
    conversation_manager = ConversationManager()
    messages = [
        {
            "role": "system",
            "content": build_system_prompt()
        }
    ]
    system_prompt = messages[0]["content"]

    print("========== JARVIS ==========")
    print("JARVIS: Hi! I'm JARVIS. How can I help you today?")

    while True:

        question = input("\nYou: ").strip()

        if not question:
            continue

        command_parts = question.split(maxsplit=1)
        command = command_parts[0].lower()

        if command in ("/exit", "exit"):
            print("JARVIS: Goodbye, Rishi!")
            break

        if command == "/new":
            conversation_manager.active_conversation_id = None
            system_prompt = build_system_prompt()
            messages = [
                {
                    "role": "system",
                    "content": system_prompt
                }
            ]
            print(
                "JARVIS: Ready for a new conversation. "
                "Send a message to begin."
            )
            continue

        if command == "/list":
            conversations = conversation_manager.list_conversations()
            if not conversations:
                print("JARVIS: No saved conversations yet.")
            else:
                print("JARVIS: Saved conversations:")
                for conversation in conversations:
                    print(
                        f"{conversation['id']}: {conversation['title']}"
                    )
            continue

        if command == "/open":
            if len(command_parts) != 2:
                print("JARVIS: Usage: /open <conversation ID>")
                continue

            try:
                conversation_id = int(command_parts[1])
                stored_messages = conversation_manager.switch_conversation(
                    conversation_id
                )
            except ValueError:
                print("JARVIS: Invalid conversation ID.")
                continue
            except LookupError as error:
                print(f"JARVIS: {error}")
                continue

            summary_state = conversation_manager.get_active_summary()
            messages = _prepare_request_messages(
                system_prompt, summary_state, stored_messages
            )
            print(f"JARVIS: Opened conversation {conversation_id}.")
            continue

        try:
            # Step 1: Detect possible memory operations
            memory_result = extract_memory(question)
            print("DEBUG:", memory_result)

            # Step 2: Validate and execute memory operation
            handled = execute_memory_action(memory_result)

            # Step 3: Refresh memory in the system prompt
            if handled:
                system_prompt = build_system_prompt()
                messages[0]["content"] = system_prompt
                continue

            # Start conversations only for normal user messages, not commands.
            if conversation_manager.active_conversation_id is None:
                conversation_manager.start_new_conversation(
                    _conversation_title(question)
                )

            # Save before requesting a response so the user's message survives
            # an Ollama/network failure.
            conversation_manager.save_user_message(question)
            stored_messages = conversation_manager.get_active_messages()
            summary_state = _maybe_update_summary(
                conversation_manager,
                system_prompt,
                stored_messages
            )
            messages = _prepare_request_messages(
                system_prompt, summary_state, stored_messages
            )

            answer = chat_with_ai(messages)

            conversation_manager.save_assistant_message(answer)

            print("\nJARVIS:", answer)

        except requests.RequestException as error:
            print("\nJARVIS: I couldn't connect to the AI engine.")
            print("Error:", error)

        except (ValueError, TypeError, LookupError) as error:
            print("\nJARVIS: Something went wrong processing that request.")
            print("Error:", error)


if __name__ == "__main__":
    main()
