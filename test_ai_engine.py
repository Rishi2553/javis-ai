import json
import unittest
from unittest.mock import Mock, patch

import ai_engine
from llm_config import LLMConfig


class AIEngineTests(unittest.TestCase):
    def setUp(self):
        self.response = Mock()
        self.response.json.return_value = {
            "message": {"content": '{"action": "none", "key": null, "value": null}'}
        }

    def test_extract_memory_uses_memory_temperature_and_json_response(self):
        with patch.object(
            ai_engine, "load_memory", return_value={"name": "Test"}
        ), patch.object(
            ai_engine.requests, "post", return_value=self.response
        ) as post:
            result = ai_engine.extract_memory("What is Python?")

        self.assertEqual(result["action"], "none")
        self.response.raise_for_status.assert_called_once_with()
        args, kwargs = post.call_args
        self.assertEqual(args[0], ai_engine.CONFIG.ollama_url)
        payload = kwargs["json"]
        self.assertEqual(payload["model"], ai_engine.CONFIG.model)
        self.assertEqual(payload["format"], "json")
        self.assertEqual(
            payload["options"]["temperature"],
            ai_engine.CONFIG.memory_extraction_temperature
        )
        self.assertEqual(
            payload["options"]["num_ctx"],
            ai_engine.CONFIG.application_context_budget_tokens
        )
        self.assertEqual(
            ai_engine.CONFIG.model_context_capacity_tokens, 32768
        )

    def test_summarization_uses_separate_request_and_prior_summary(self):
        self.response.json.return_value = {
            "message": {"content": "Updated factual summary"}
        }
        source_messages = [
            {"id": 1, "role": "user", "content": "Question"},
            {"id": 2, "role": "assistant", "content": "Answer"}
        ]
        with patch.object(
            ai_engine.requests, "post", return_value=self.response
        ) as post:
            result = ai_engine.summarize_conversation(
                "Earlier summary", source_messages
            )

        self.assertEqual(result, "Updated factual summary")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(
            [message["role"] for message in payload["messages"]],
            ["system", "user"]
        )
        summary_input = json.loads(payload["messages"][1]["content"])
        self.assertEqual(summary_input["previous_summary"], "Earlier summary")
        self.assertEqual(
            summary_input["messages_to_incorporate"],
            [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Answer"}
            ]
        )
        self.assertEqual(
            payload["options"]["temperature"],
            ai_engine.CONFIG.summarization_temperature
        )
        self.assertEqual(
            payload["options"]["num_predict"],
            ai_engine.CONFIG.summarization_max_tokens
        )
        self.assertEqual(
            payload["options"]["num_ctx"],
            ai_engine.CONFIG.application_context_budget_tokens
        )

    def test_empty_summary_is_rejected(self):
        self.response.json.return_value = {
            "message": {"content": "  "}
        }
        with patch.object(
            ai_engine.requests, "post", return_value=self.response
        ):
            with self.assertRaisesRegex(ValueError, "empty conversation summary"):
                ai_engine.summarize_conversation("", [])

    def test_operation_temperatures_are_independently_configurable(self):
        defaults = LLMConfig()
        self.assertEqual(defaults.model, "qwen2.5:3b")
        self.assertEqual(
            defaults.model_context_capacity_tokens, 32768
        )
        self.assertEqual(defaults.application_context_budget_tokens, 8000)
        self.assertEqual(defaults.temperature_for("conversation"), 0.7)
        self.assertEqual(defaults.temperature_for("memory_extraction"), 0.1)
        self.assertEqual(defaults.temperature_for("summarization"), 0.2)
        self.assertEqual(defaults.temperature_for("tool_decision"), 0.0)

        config = LLMConfig(
            conversation_temperature=0.61,
            memory_extraction_temperature=0.12,
            summarization_temperature=0.23,
            tool_decision_temperature=0.04
        )

        self.assertEqual(config.temperature_for("conversation"), 0.61)
        self.assertEqual(config.temperature_for("memory_extraction"), 0.12)
        self.assertEqual(config.temperature_for("summarization"), 0.23)
        self.assertEqual(config.temperature_for("tool_decision"), 0.04)
