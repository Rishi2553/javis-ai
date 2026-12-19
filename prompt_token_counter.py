from typing import Optional

from context_tokenizer import TokenCounter, create_token_counter
from llm_config import CONFIG
from ollama_prompt_renderer import render_ollama_prompt


def count_ollama_prompt_tokens(
    messages, config=CONFIG, token_counter: Optional[TokenCounter] = None
) -> int:
    """Render Ollama messages and count tokens in the complete prompt."""
    rendered_prompt = render_ollama_prompt(messages)
    counter = (
        token_counter
        if token_counter is not None
        else create_token_counter(config)
    )
    return counter.count_tokens(rendered_prompt)
