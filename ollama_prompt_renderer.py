from collections.abc import Mapping


_ASSISTANT_PREFIX = "<|im_start|>assistant\n"
_MESSAGE_START = "<|im_start|>"
_MESSAGE_END = "<|im_end|>"
_SUPPORTED_ROLES = {"system", "user", "assistant"}


def render_ollama_prompt(messages):
    """Render structured messages using the text-only Qwen Ollama template."""
    if not isinstance(messages, list):
        raise TypeError("messages must be a list")

    systems = []
    conversation = []
    previous_role = None
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise TypeError(f"message at index {index} must be a mapping")
        if "role" not in message or "content" not in message:
            raise ValueError(
                f"message at index {index} must include role and content"
            )

        role = message["role"]
        content = message["content"]
        if not isinstance(role, str):
            raise TypeError(f"message role at index {index} must be a string")
        if role not in _SUPPORTED_ROLES:
            raise ValueError(
                f"unsupported message role at index {index}: {role}"
            )
        if not isinstance(content, str):
            raise TypeError(
                f"message content at index {index} must be a string"
            )

        if role == "system":
            systems.append(content)
        elif conversation and previous_role == role:
            previous_content = conversation[-1][1]
            conversation[-1] = (
                role,
                f"{previous_content}\n\n{content}",
            )
        else:
            conversation.append((role, content))
        previous_role = role

    rendered = []
    if systems:
        system_content = "\n\n".join(systems)
        rendered.append(
            f"{_MESSAGE_START}system\n{system_content}{_MESSAGE_END}"
        )

    for index, (role, content) in enumerate(conversation):
        rendered.append(f"{_MESSAGE_START}{role}\n{content}")
        is_last = index == len(conversation) - 1
        if role == "user" or not is_last:
            rendered.append(_MESSAGE_END)

    if not conversation or conversation[-1][0] != "assistant":
        rendered.append(_ASSISTANT_PREFIX)

    return "".join(rendered)
