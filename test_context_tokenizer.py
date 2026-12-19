import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from context_tokenizer import (
    Qwen2TokenCounter,
    TokenCounter,
    TokenCounterError,
    TokenizerCompatibilityError,
    TokenizerConfigurationError,
    create_token_counter
)
from llm_config import LLMConfig


TOKENIZER_FIXTURE = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [
        {"id": 151643, "content": "<|endoftext|>", "special": True},
        {"id": 151645, "content": "<|im_end|>", "special": True}
    ],
    "normalizer": None,
    "pre_tokenizer": {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": True
    },
    "post_processor": None,
    "decoder": None,
    "model": {
        "type": "BPE",
        "vocab": {"hello": 1},
        "merges": []
    }
}


class ContextTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.tokenizer_path = Path(self.temporary_directory.name) / "tokenizer.json"
        self.tokenizer_path.write_text(
            json.dumps(TOKENIZER_FIXTURE),
            encoding="utf-8"
        )
        self.config = LLMConfig(
            model="qwen2.5:3b",
            tokenizer_implementation="qwen2",
            tokenizer_json_path=str(self.tokenizer_path)
        )

    def install_tokenizers_mock(self, tokenizer):
        def load_fixture(path):
            fixture = json.loads(Path(path).read_text(encoding="utf-8"))
            if fixture.get("model", {}).get("type") != "BPE":
                raise ValueError("invalid tokenizer model")
            return tokenizer

        from_file = Mock(side_effect=load_fixture)
        tokenizers_module = types.ModuleType("tokenizers")
        tokenizers_module.Tokenizer = types.SimpleNamespace(
            from_file=from_file
        )
        tokenizers_module.from_pretrained = Mock(
            side_effect=AssertionError("automatic downloads are forbidden")
        )
        self.tokenizers_module = tokenizers_module
        self.from_file = from_file
        patcher = patch.dict(sys.modules, {"tokenizers": tokenizers_module})
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def make_tokenizer(counts=None, encode_error=None):
        tokenizer = Mock()
        if encode_error is not None:
            tokenizer.encode.side_effect = encode_error
        else:
            counts = counts or {}
            tokenizer.encode.side_effect = lambda text, **_kwargs: (
                types.SimpleNamespace(ids=list(range(counts[text])))
            )
        return tokenizer

    def test_loads_valid_local_tokenizer_fixture_with_from_file(self):
        tokenizer = self.make_tokenizer({"hello": 1})
        self.install_tokenizers_mock(tokenizer)
        counter = Qwen2TokenCounter(self.config)

        counter.validate()

        self.from_file.assert_called_once_with(str(self.tokenizer_path))
        tokenizer_data = json.loads(self.tokenizer_path.read_text(
            encoding="utf-8"
        ))
        self.assertEqual(tokenizer_data["model"]["type"], "BPE")

    def test_counter_implements_model_independent_protocol(self):
        counter = create_token_counter(self.config)

        self.assertIsInstance(counter, TokenCounter)
        self.assertEqual(counter.supported_model_family, "qwen2")

    def test_counts_ordinary_text(self):
        tokenizer = self.make_tokenizer({"hello world": 2})
        self.install_tokenizers_mock(tokenizer)
        counter = Qwen2TokenCounter(self.config)

        self.assertEqual(counter.count_tokens("hello world"), 2)

    def test_counts_unicode_and_punctuation(self):
        prompt = "你好, JARVIS! — café."
        tokenizer = self.make_tokenizer({prompt: 7})
        self.install_tokenizers_mock(tokenizer)
        counter = Qwen2TokenCounter(self.config)

        self.assertEqual(counter.count_tokens(prompt), 7)
        tokenizer.encode.assert_called_once_with(
            prompt,
            add_special_tokens=False
        )

    def test_special_token_strings_are_counted_as_rendered(self):
        prompt = "<|im_start|>user\nhello<|im_end|>"
        tokenizer = self.make_tokenizer({prompt: 4})
        self.install_tokenizers_mock(tokenizer)
        counter = Qwen2TokenCounter(self.config)

        self.assertEqual(counter.count_tokens(prompt), 4)
        tokenizer.encode.assert_called_once_with(
            prompt,
            add_special_tokens=False
        )

    def test_missing_tokenizer_file_raises_clear_error(self):
        self.config.tokenizer_json_path = str(
            Path(self.temporary_directory.name) / "missing.json"
        )
        counter = Qwen2TokenCounter(self.config)

        with self.assertRaisesRegex(
            TokenizerConfigurationError, "does not exist"
        ):
            counter.validate()

    def test_missing_tokenizer_path_is_reported(self):
        self.config.tokenizer_json_path = None

        with self.assertRaisesRegex(
            TokenizerConfigurationError, "No local tokenizer JSON path"
        ):
            Qwen2TokenCounter(self.config).validate()

    def test_missing_tokenizers_dependency_raises_clear_error(self):
        with patch(
            "context_tokenizer.importlib.import_module",
            side_effect=ImportError("tokenizers unavailable")
        ):
            with self.assertRaisesRegex(
                TokenizerConfigurationError,
                "package is required"
            ):
                Qwen2TokenCounter(self.config).validate()

    def test_invalid_tokenizer_file_raises_clear_error(self):
        self.tokenizer_path.write_text("{ invalid json", encoding="utf-8")
        self.install_tokenizers_mock(self.make_tokenizer())
        counter = Qwen2TokenCounter(self.config)

        with self.assertRaisesRegex(
            TokenizerConfigurationError, "Tokenizer JSON is invalid"
        ):
            counter.validate()

    def test_incompatible_tokenizer_metadata_is_rejected(self):
        incompatible_fixture = dict(TOKENIZER_FIXTURE)
        incompatible_fixture["model"] = {
            "type": "WordLevel",
            "vocab": {"hello": 1}
        }
        self.tokenizer_path.write_text(
            json.dumps(incompatible_fixture),
            encoding="utf-8"
        )

        with self.assertRaisesRegex(
            TokenizerCompatibilityError, "must use a BPE model"
        ):
            Qwen2TokenCounter(self.config).validate()

    def test_expected_model_identity_mismatch_is_rejected(self):
        self.config.tokenizer_expected_model_identity = "qwen2.5:7b"
        self.install_tokenizers_mock(self.make_tokenizer())
        counter = Qwen2TokenCounter(self.config)

        with self.assertRaisesRegex(
            TokenizerCompatibilityError, "expects model"
        ):
            counter.validate()

    def test_non_qwen_model_is_rejected(self):
        self.config.model = "llama3.2:3b"
        self.install_tokenizers_mock(self.make_tokenizer())
        counter = Qwen2TokenCounter(self.config)

        with self.assertRaisesRegex(
            TokenizerCompatibilityError, "does not support"
        ):
            counter.validate()

    def test_expected_sha256_is_checked_when_configured(self):
        tokenizer_bytes = self.tokenizer_path.read_bytes()
        self.config.tokenizer_sha256 = hashlib.sha256(
            tokenizer_bytes
        ).hexdigest()
        tokenizer = self.make_tokenizer()
        self.install_tokenizers_mock(tokenizer)

        Qwen2TokenCounter(self.config).validate()

        self.from_file.assert_called_once_with(str(self.tokenizer_path))

        self.config.tokenizer_sha256 = "0" * 64
        with self.assertRaisesRegex(
            TokenizerCompatibilityError, "SHA-256 mismatch"
        ):
            Qwen2TokenCounter(self.config).validate()

    def test_uses_local_loader_and_never_automatically_downloads(self):
        self.install_tokenizers_mock(self.make_tokenizer({"hello": 1}))
        counter = create_token_counter(self.config)

        self.assertEqual(counter.count_tokens("hello"), 1)
        self.from_file.assert_called_once_with(str(self.tokenizer_path))
        self.tokenizers_module.from_pretrained.assert_not_called()

    def test_tokenizer_failure_does_not_fall_back_to_byte_estimator(self):
        tokenizer = self.make_tokenizer(
            encode_error=RuntimeError("tokenizer failed")
        )
        self.install_tokenizers_mock(tokenizer)
        counter = Qwen2TokenCounter(self.config)

        with patch(
            "context_manager.estimate_text_tokens",
            side_effect=AssertionError("byte estimator must not be used")
        ) as byte_estimator:
            with self.assertRaisesRegex(
                TokenCounterError, "could not encode"
            ):
                counter.count_tokens("hello")

        byte_estimator.assert_not_called()

    def test_unknown_implementation_selection_raises(self):
        self.config.tokenizer_implementation = "unknown"

        with self.assertRaisesRegex(
            TokenizerConfigurationError, "Unsupported tokenizer"
        ):
            create_token_counter(self.config)


if __name__ == "__main__":
    unittest.main()
