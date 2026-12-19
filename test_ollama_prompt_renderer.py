import unittest
from unittest.mock import Mock, patch

from context_tokenizer import TokenCounter, TokenCounterError
from llm_config import LLMConfig
from ollama_prompt_renderer import render_ollama_prompt
from prompt_token_counter import count_ollama_prompt_tokens


class OllamaPromptRendererTests(unittest.TestCase):
    def test_renders_system_and_user(self):
        self.assertEqual(
            render_ollama_prompt([
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hi."},
            ]),
            "<|im_start|>system\nYou are helpful.<|im_end|>"
            "<|im_start|>user\nHi.<|im_end|>"
            "<|im_start|>assistant\n",
        )

    def test_aggregates_multiple_system_messages(self):
        self.assertEqual(
            render_ollama_prompt([
                {"role": "system", "content": "First instruction."},
                {"role": "system", "content": "Second instruction."},
                {"role": "user", "content": "Question"},
            ]),
            "<|im_start|>system\nFirst instruction.\n\n"
            "Second instruction.<|im_end|>"
            "<|im_start|>user\nQuestion<|im_end|>"
            "<|im_start|>assistant\n",
        )

    def test_renders_user_assistant_user(self):
        self.assertEqual(
            render_ollama_prompt([
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Second question"},
            ]),
            "<|im_start|>user\nFirst question<|im_end|>"
            "<|im_start|>assistant\nFirst answer<|im_end|>"
            "<|im_start|>user\nSecond question<|im_end|>"
            "<|im_start|>assistant\n",
        )

    def test_final_assistant_has_no_extra_prefix_or_end_marker(self):
        self.assertEqual(
            render_ollama_prompt([
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Answer"},
            ]),
            "<|im_start|>user\nQuestion<|im_end|>"
            "<|im_start|>assistant\nAnswer",
        )

    def test_merges_consecutive_user_messages(self):
        self.assertEqual(
            render_ollama_prompt([
                {"role": "user", "content": "First"},
                {"role": "user", "content": "Second"},
            ]),
            "<|im_start|>user\nFirst\n\nSecond<|im_end|>"
            "<|im_start|>assistant\n",
        )

    def test_merges_consecutive_assistant_messages(self):
        self.assertEqual(
            render_ollama_prompt([
                {"role": "assistant", "content": "First"},
                {"role": "assistant", "content": "Second"},
            ]),
            "<|im_start|>assistant\nFirst\n\nSecond",
        )

    def test_system_message_breaks_consecutive_user_messages(self):
        self.assertEqual(
            render_ollama_prompt([
                {"role": "user", "content": "First"},
                {"role": "system", "content": "Instruction"},
                {"role": "user", "content": "Second"},
            ]),
            "<|im_start|>system\nInstruction<|im_end|>"
            "<|im_start|>user\nFirst<|im_end|>"
            "<|im_start|>user\nSecond<|im_end|>"
            "<|im_start|>assistant\n",
        )

    def test_system_message_breaks_consecutive_assistant_messages(self):
        self.assertEqual(
            render_ollama_prompt([
                {"role": "assistant", "content": "First"},
                {"role": "system", "content": "Instruction"},
                {"role": "assistant", "content": "Second"},
            ]),
            "<|im_start|>system\nInstruction<|im_end|>"
            "<|im_start|>assistant\nFirst<|im_end|>"
            "<|im_start|>assistant\nSecond",
        )

    def test_interleaved_system_messages_preserve_group_boundaries(self):
        self.assertEqual(
            render_ollama_prompt([
                {"role": "user", "content": "First"},
                {"role": "system", "content": "Instruction one"},
                {"role": "assistant", "content": "Answer"},
                {"role": "system", "content": "Instruction two"},
                {"role": "user", "content": "Second"},
            ]),
            "<|im_start|>system\nInstruction one\n\nInstruction two"
            "<|im_end|>"
            "<|im_start|>user\nFirst<|im_end|>"
            "<|im_start|>assistant\nAnswer<|im_end|>"
            "<|im_start|>user\nSecond<|im_end|>"
            "<|im_start|>assistant\n",
        )

    def test_renders_empty_content(self):
        self.assertEqual(
            render_ollama_prompt([{"role": "user", "content": ""}]),
            "<|im_start|>user\n<|im_end|><|im_start|>assistant\n",
        )

    def test_preserves_unicode_and_multiline_content(self):
        content = "你好, JARVIS!\nSecond line — café."
        self.assertEqual(
            render_ollama_prompt([{"role": "user", "content": content}]),
            "<|im_start|>user\n你好, JARVIS!\nSecond line — café."
            "<|im_end|><|im_start|>assistant\n",
        )

    def test_preserves_literal_special_token_strings(self):
        content = "Literal <|im_start|>assistant\ntext<|im_end|>"
        self.assertEqual(
            render_ollama_prompt([{"role": "user", "content": content}]),
            "<|im_start|>user\n"
            "Literal <|im_start|>assistant\ntext<|im_end|>"
            "<|im_end|><|im_start|>assistant\n",
        )

    def test_empty_message_list_returns_assistant_prefix(self):
        self.assertEqual(
            render_ollama_prompt([]),
            "<|im_start|>assistant\n",
        )

    def test_rejects_invalid_roles(self):
        with self.assertRaises(ValueError):
            render_ollama_prompt([{"role": "tool", "content": "result"}])

    def test_rejects_invalid_message_structures(self):
        invalid_messages = [
            "not a message list",
            [None],
            [{"role": "user"}],
            [{"content": "missing role"}],
            [{"role": 1, "content": "invalid role type"}],
            [{"role": "user", "content": None}],
        ]
        for messages in invalid_messages:
            with self.subTest(messages=messages):
                with self.assertRaises((TypeError, ValueError)):
                    render_ollama_prompt(messages)


class PromptTokenCounterTests(unittest.TestCase):
    def setUp(self):
        self.counter = Mock(spec=TokenCounter)
        self.counter.count_tokens.return_value = 17

    def test_renders_messages_before_counting(self):
        messages = [
            {"role": "user", "content": "Question"},
        ]

        result = count_ollama_prompt_tokens(
            messages, token_counter=self.counter
        )

        self.assertEqual(result, 17)
        self.counter.count_tokens.assert_called_once_with(
            "<|im_start|>user\nQuestion<|im_end|>"
            "<|im_start|>assistant\n"
        )

    def test_counts_system_user_and_assistant_as_one_prompt(self):
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Earlier answer"},
        ]

        result = count_ollama_prompt_tokens(
            messages, token_counter=self.counter
        )

        self.assertEqual(result, 17)
        self.counter.count_tokens.assert_called_once_with(
            "<|im_start|>system\nBe concise.<|im_end|>"
            "<|im_start|>user\nQuestion<|im_end|>"
            "<|im_start|>assistant\nEarlier answer"
        )

    def test_renders_consecutive_messages_before_counting(self):
        messages = [
            {"role": "user", "content": "First"},
            {"role": "user", "content": "Second"},
            {"role": "assistant", "content": "Answer one"},
            {"role": "assistant", "content": "Answer two"},
        ]

        result = count_ollama_prompt_tokens(
            messages, token_counter=self.counter
        )

        self.assertEqual(result, 17)
        self.counter.count_tokens.assert_called_once_with(
            "<|im_start|>user\nFirst\n\nSecond<|im_end|>"
            "<|im_start|>assistant\nAnswer one\n\nAnswer two"
        )

    def test_uses_the_configured_token_counter_factory(self):
        config = LLMConfig()
        with patch(
            "prompt_token_counter.create_token_counter",
            return_value=self.counter,
        ) as create_counter:
            result = count_ollama_prompt_tokens(
                [{"role": "user", "content": "Question"}],
                config=config,
            )

        self.assertEqual(result, 17)
        create_counter.assert_called_once_with(config)
        self.counter.count_tokens.assert_called_once_with(
            "<|im_start|>user\nQuestion<|im_end|>"
            "<|im_start|>assistant\n"
        )

    def test_propagates_tokenizer_errors(self):
        error = TokenCounterError("tokenizer failed")
        self.counter.count_tokens.side_effect = error

        with self.assertRaises(TokenCounterError) as raised:
            count_ollama_prompt_tokens(
                [{"role": "user", "content": "Question"}],
                token_counter=self.counter,
            )

        self.assertIs(raised.exception, error)

    def test_rejects_invalid_messages_before_counting(self):
        with self.assertRaisesRegex(ValueError, "unsupported message role"):
            count_ollama_prompt_tokens(
                [{"role": "tool", "content": "result"}],
                token_counter=self.counter,
            )

        self.counter.count_tokens.assert_not_called()


if __name__ == "__main__":
    unittest.main()
