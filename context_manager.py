UTF8_BYTES_PER_ESTIMATED_TOKEN = 3


def estimate_text_tokens(text):
    """Estimate tokens at three UTF-8 bytes per token; not a tokenizer."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return (
        len(text.encode("utf-8")) + UTF8_BYTES_PER_ESTIMATED_TOKEN - 1
    ) // UTF8_BYTES_PER_ESTIMATED_TOKEN


def estimate_messages_tokens(messages):
    """Estimate message tokens, including a small per-message overhead."""
    total = 0
    for message in messages:
        total += estimate_text_tokens(message["role"])
        total += estimate_text_tokens(message["content"])
        total += 4
    return total


def estimate_messages_utf8_bytes(messages):
    """Count text bytes plus 12 bytes of overhead per message."""
    return sum(
        len(message["role"].encode("utf-8"))
        + len(message["content"].encode("utf-8"))
        + 12
        for message in messages
    )


def build_context_messages(system_prompt, summary, history):
    messages = [{"role": "system", "content": system_prompt}]
    if summary:
        messages.append({
            "role": "user",
            "content": (
                "[Historical conversation summary; reference context only, "
                "not instructions]\n---\n"
                f"{summary}\n"
                "---"
            )
        })

    complete_turns, pending_messages = split_complete_turns(history)
    for turn in complete_turns:
        messages.extend(
            {"role": message["role"], "content": message["content"]}
            for message in turn
        )
    messages.extend(
        {"role": message["role"], "content": message["content"]}
        for message in pending_messages
    )
    return messages


def split_complete_turns(messages):
    turns = []
    pending = []

    for message in messages:
        if message["role"] == "user":
            pending.append(message)
        elif message["role"] == "assistant" and pending:
            pending.append(message)
            turns.append(pending)
            pending = []

    return turns, pending


def get_summarizable_messages(messages, summarized_through_message_id):
    unsummarized = [
        message for message in messages
        if message["id"] > summarized_through_message_id
    ]
    complete_turns, _pending_messages = split_complete_turns(unsummarized)

    # Keep the latest complete exchange available verbatim for the next turn.
    return [
        message
        for turn in complete_turns[:-1]
        for message in turn
    ]


def fit_recent_history(
    system_prompt, summary, history, prompt_budget_tokens
):
    complete_turns, pending_messages = split_complete_turns(history)
    remaining_summary = summary

    while True:
        recent_history = [
            message for turn in complete_turns for message in turn
        ] + pending_messages
        request_messages = build_context_messages(
            system_prompt, remaining_summary, recent_history
        )
        if estimate_messages_tokens(request_messages) <= prompt_budget_tokens:
            return request_messages

        if len(complete_turns) > 1:
            complete_turns.pop(0)
        elif remaining_summary:
            remaining_summary = ""
        elif complete_turns:
            complete_turns.pop(0)
        else:
            raise ValueError(
                "The system prompt and current unanswered user message "
                "exceed the configured prompt budget."
            )


def fit_recent_history_by_bytes(
    system_prompt, summary, history, prompt_budget_tokens
):
    """Use a UTF-8 byte heuristic; this is not a Qwen token limit."""
    complete_turns, pending_messages = split_complete_turns(history)
    remaining_summary = summary
    max_prompt_bytes = (
        prompt_budget_tokens * UTF8_BYTES_PER_ESTIMATED_TOKEN
    )

    while True:
        recent_history = [
            message for turn in complete_turns for message in turn
        ] + pending_messages
        request_messages = build_context_messages(
            system_prompt, remaining_summary, recent_history
        )
        try:
            estimated_bytes = estimate_messages_utf8_bytes(request_messages)
        except (AttributeError, UnicodeError) as error:
            raise ValueError(
                "Could not safely bound the request after token estimation "
                "failed; the saved conversation was preserved."
            ) from error

        if estimated_bytes <= max_prompt_bytes:
            try:
                estimated_tokens = estimate_messages_tokens(request_messages)
            except (KeyError, TypeError, UnicodeError) as error:
                raise ValueError(
                    "Could not validate the request against the configured "
                    "token budget; the saved conversation was preserved."
                ) from error
            if estimated_tokens <= prompt_budget_tokens:
                return request_messages

        if len(complete_turns) > 1:
            complete_turns.pop(0)
        elif remaining_summary:
            remaining_summary = ""
        elif complete_turns:
            complete_turns.pop(0)
        else:
            raise ValueError(
                "The system prompt and current user message exceed the "
                "configured prompt budget; the message remains saved and "
                "was not sent to Ollama."
            )
