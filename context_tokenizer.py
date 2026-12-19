import hashlib
import hmac
import importlib
import json
from pathlib import Path
import re
from typing import Optional, Protocol, runtime_checkable

from llm_config import CONFIG


class TokenCounterError(ValueError):
    """Raised when a configured token counter cannot safely count a prompt."""


class TokenizerConfigurationError(TokenCounterError):
    """Raised when tokenizer configuration or local files are invalid."""


class TokenizerCompatibilityError(TokenizerConfigurationError):
    """Raised when a tokenizer does not match the active model identity."""


@runtime_checkable
class TokenCounter(Protocol):
    @property
    def supported_model_family(self) -> str:
        ...

    def validate(self, active_model: Optional[str] = None) -> None:
        ...

    def count_tokens(self, rendered_prompt: str) -> int:
        ...


class Qwen2TokenCounter:
    supported_model_family = "qwen2"

    def __init__(self, config=CONFIG):
        self.config = config
        self._tokenizer = None
        self._loaded_path = None

    def validate(self, active_model: Optional[str] = None) -> None:
        """Check model family and file markers; a SHA pins the exact file."""
        model = active_model or self.config.model
        if not isinstance(model, str) or not model.strip():
            raise TokenizerCompatibilityError(
                "An active Ollama model identity is required."
            )

        model_name = model.split(":", 1)[0].rsplit("/", 1)[-1].lower()
        if model_name != "qwen2" and not model_name.startswith("qwen2."):
            raise TokenizerCompatibilityError(
                f"The Qwen2 tokenizer does not support model identity "
                f"{model!r}."
            )

        expected_model = self.config.tokenizer_expected_model_identity
        if expected_model and model != expected_model:
            raise TokenizerCompatibilityError(
                f"Configured tokenizer expects model "
                f"{expected_model!r}, but the active model is {model!r}."
            )

        configured_path = self.config.tokenizer_json_path
        if not configured_path:
            raise TokenizerConfigurationError(
                "No local tokenizer JSON path is configured."
            )

        path = Path(configured_path).expanduser()
        if not path.is_file():
            raise TokenizerConfigurationError(
                f"Tokenizer JSON file does not exist: {path}"
            )

        expected_sha256 = self.config.tokenizer_sha256
        if expected_sha256 is not None:
            if (
                not isinstance(expected_sha256, str)
                or re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256) is None
            ):
                raise TokenizerConfigurationError(
                    "Configured tokenizer SHA-256 must contain exactly "
                    "64 hexadecimal characters."
                )

            try:
                actual_sha256 = _file_sha256(path)
            except OSError as error:
                raise TokenizerConfigurationError(
                    f"Could not read tokenizer JSON file: {path}"
                ) from error

            if not hmac.compare_digest(
                actual_sha256, expected_sha256.lower()
            ):
                raise TokenizerCompatibilityError(
                    f"Tokenizer SHA-256 mismatch for {path}."
                )

        _validate_qwen2_tokenizer_json(path)

        if self._tokenizer is None or self._loaded_path != path:
            try:
                tokenizers = importlib.import_module("tokenizers")
            except ImportError as error:
                raise TokenizerConfigurationError(
                    "The Hugging Face 'tokenizers' package is required to "
                    "load the configured local tokenizer JSON."
                ) from error

            try:
                self._tokenizer = tokenizers.Tokenizer.from_file(str(path))
            except Exception as error:
                raise TokenizerConfigurationError(
                    f"Could not load a valid tokenizer JSON file from {path}."
                ) from error

            self._loaded_path = path

    def count_tokens(self, rendered_prompt: str) -> int:
        if not isinstance(rendered_prompt, str):
            raise TypeError("rendered_prompt must be a string")

        self.validate()
        try:
            encoding = self._tokenizer.encode(
                rendered_prompt,
                add_special_tokens=False
            )
        except Exception as error:
            raise TokenCounterError(
                "The Qwen2 tokenizer could not encode the rendered prompt."
            ) from error

        return len(encoding.ids)


def create_token_counter(config=CONFIG) -> TokenCounter:
    implementation = config.tokenizer_implementation
    if implementation == "qwen2":
        return Qwen2TokenCounter(config)

    raise TokenizerConfigurationError(
        f"Unsupported tokenizer implementation: {implementation!r}."
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as tokenizer_file:
        for chunk in iter(lambda: tokenizer_file.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_qwen2_tokenizer_json(path: Path) -> None:
    try:
        with path.open(encoding="utf-8") as tokenizer_file:
            data = json.load(tokenizer_file)
    except (OSError, UnicodeError, ValueError) as error:
        raise TokenizerConfigurationError(
            f"Tokenizer JSON is invalid or unreadable: {path}"
        ) from error

    if not isinstance(data, dict):
        raise TokenizerConfigurationError(
            "Tokenizer JSON root must be an object."
        )

    model = data.get("model")
    if not isinstance(model, dict):
        raise TokenizerConfigurationError(
            "Tokenizer JSON must define a model object."
        )
    if model.get("type") != "BPE":
        raise TokenizerCompatibilityError(
            "The Qwen2 tokenizer JSON must use a BPE model."
        )

    if not _contains_component(data.get("pre_tokenizer"), "ByteLevel"):
        raise TokenizerCompatibilityError(
            "The tokenizer JSON does not contain the Qwen2 byte-level "
            "pre-tokenizer."
        )

    vocab = model.get("vocab")
    if not isinstance(vocab, dict):
        raise TokenizerConfigurationError(
            "Tokenizer JSON must define a BPE vocabulary object."
        )
    tokens_by_id = {
        token_id: token
        for token, token_id in vocab.items()
        if isinstance(token_id, int) and not isinstance(token_id, bool)
    }
    added_tokens = data.get("added_tokens", [])
    if not isinstance(added_tokens, list):
        raise TokenizerConfigurationError(
            "Tokenizer JSON added_tokens must be a list."
        )
    for added_token in added_tokens:
        if isinstance(added_token, dict):
            token_id = added_token.get("id")
            token = added_token.get("content")
            if isinstance(token_id, int) and isinstance(token, str):
                tokens_by_id[token_id] = token

    expected_tokens = {
        151643: "<|endoftext|>",
        151645: "<|im_end|>"
    }
    for token_id, expected_token in expected_tokens.items():
        if tokens_by_id.get(token_id) != expected_token:
            raise TokenizerCompatibilityError(
                f"The tokenizer JSON does not map Qwen2 token ID "
                f"{token_id} to {expected_token!r}."
            )


def _contains_component(value, component_type: str) -> bool:
    if isinstance(value, dict):
        if value.get("type") == component_type:
            return True
        return any(
            _contains_component(child, component_type)
            for child in value.values()
        )
    if isinstance(value, list):
        return any(
            _contains_component(child, component_type)
            for child in value
        )
    return False
