from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMConfig:
    ollama_url: str = "http://localhost:11434/api/chat"
    model: str = "qwen2.5:3b"
    tokenizer_implementation: str = "qwen2"
    tokenizer_json_path: Optional[str] = None
    tokenizer_sha256: Optional[str] = None
    tokenizer_expected_model_identity: Optional[str] = None
    model_context_capacity_tokens: int = 32768
    application_context_budget_tokens: int = 8000
    response_reserve_tokens: int = 1024
    summarization_threshold_ratio: float = 0.75
    summarization_max_tokens: int = 1200
    request_timeout_seconds: int = 120
    conversation_temperature: float = 0.7
    memory_extraction_temperature: float = 0.1
    summarization_temperature: float = 0.2
    tool_decision_temperature: float = 0.0

    @property
    def runtime_context_tokens(self):
        return min(
            self.application_context_budget_tokens,
            self.model_context_capacity_tokens
        )

    @property
    def prompt_budget_tokens(self):
        return max(
            0, self.runtime_context_tokens - self.response_reserve_tokens
        )

    @property
    def summarization_threshold_tokens(self):
        return int(
            self.application_context_budget_tokens
            * self.summarization_threshold_ratio
        )

    def temperature_for(self, operation):
        temperatures = {
            "conversation": self.conversation_temperature,
            "memory_extraction": self.memory_extraction_temperature,
            "summarization": self.summarization_temperature,
            "tool_decision": self.tool_decision_temperature
        }
        try:
            return temperatures[operation]
        except KeyError as error:
            raise ValueError(f"Unknown LLM operation: {operation}") from error


CONFIG = LLMConfig()
