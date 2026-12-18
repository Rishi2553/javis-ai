from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import conversation_db
import main
import requests
from context_manager import (
    build_context_messages,
    estimate_messages_tokens,
    estimate_messages_utf8_bytes,
    fit_recent_history,
    fit_recent_history_by_bytes,
    get_summarizable_messages
)
from llm_config import CONFIG


class MainConversationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

        database_path = (
            Path(self.temporary_directory.name) / "memory" / "test.sqlite"
        )
        database_path_patch = patch.object(
            conversation_db, "DATABASE_PATH", database_path
        )
        database_path_patch.start()
        self.addCleanup(database_path_patch.stop)

        self.prompt_patch = patch.object(
            main, "build_system_prompt", return_value="System prompt"
        )
        self.prompt_mock = self.prompt_patch.start()
        self.addCleanup(self.prompt_patch.stop)

        self.extract_patch = patch.object(
            main, "extract_memory",
            return_value={"action": "none", "key": None, "value": None}
        )
        self.extract_mock = self.extract_patch.start()
        self.addCleanup(self.extract_patch.stop)

        self.memory_action_patch = patch.object(
            main, "execute_memory_action", return_value=False
        )
        self.memory_action_mock = self.memory_action_patch.start()
        self.addCleanup(self.memory_action_patch.stop)

    def run_main(self, inputs):
        output = StringIO()
        with patch("builtins.input", side_effect=inputs):
            with redirect_stdout(output):
                main.main()
        return output.getvalue()

    def test_startup_is_lazy_and_empty_input_creates_no_conversation(self):
        output = self.run_main(["", "/exit"])

        self.assertIn("Hi! I'm JARVIS.", output)
        self.assertEqual(conversation_db.get_all_conversations(), [])

    def test_messages_are_saved_once_and_user_is_saved_before_ollama(self):
        responses = iter(("First answer", "Second answer"))
        message_snapshots = []

        def chat(messages):
            message_snapshots.append([dict(message) for message in messages])
            conversations = conversation_db.get_all_conversations()
            self.assertEqual(len(conversations), 1)
            saved_messages = conversation_db.get_messages(
                conversations[0]["id"]
            )
            if len(message_snapshots) == 1:
                self.assertEqual(
                    [(message["role"], message["content"])
                     for message in saved_messages],
                    [("user", "What is Python?")]
                )
            else:
                self.assertEqual(
                    [(message["role"], message["content"])
                     for message in saved_messages],
                    [
                        ("user", "What is Python?"),
                        ("assistant", "First answer"),
                        ("user", "How does it work?")
                    ]
                )
            return next(responses)

        with patch.object(main, "chat_with_ai", side_effect=chat):
            self.run_main([
                "What is Python?",
                "How does it work?",
                "/exit"
            ])

        conversations = conversation_db.get_all_conversations()
        self.assertEqual(len(conversations), 1)
        self.assertEqual(conversations[0]["title"], "What is Python?")
        messages = conversation_db.get_messages(conversations[0]["id"])
        self.assertEqual(
            [(message["role"], message["content"]) for message in messages],
            [
                ("user", "What is Python?"),
                ("assistant", "First answer"),
                ("user", "How does it work?"),
                ("assistant", "Second answer")
            ]
        )
        self.assertEqual(
            [message["role"] for message in message_snapshots[0]],
            ["system", "user"]
        )

    def test_long_first_message_produces_a_truncated_title(self):
        question = "Explain this topic " + "in much greater detail " * 8
        with patch.object(main, "chat_with_ai", return_value="Answer"):
            self.run_main([question, "/exit"])

        title = conversation_db.get_all_conversations()[0]["title"]
        self.assertLessEqual(len(title), main.MAX_CONVERSATION_TITLE_LENGTH)
        self.assertTrue(title.endswith("..."))

    def test_new_resets_history_and_waits_for_the_next_user_message(self):
        chat_messages = []
        with patch.object(
            main,
            "chat_with_ai",
            side_effect=lambda messages: (
                chat_messages.append([dict(message) for message in messages])
                or "Answer"
            )
        ):
            output = self.run_main([
                "First question",
                "/new",
                "/list",
                "Second question",
                "/exit"
            ])

        conversations = conversation_db.get_all_conversations()
        self.assertEqual(len(conversations), 2)
        first_conversation = next(
            conversation
            for conversation in conversations
            if conversation["title"] == "First question"
        )
        self.assertIn(
            f"{first_conversation['id']}: First question",
            output
        )
        self.assertEqual(
            [(message["role"], message["content"])
             for message in chat_messages[1]],
            [("system", "System prompt"), ("user", "Second question")]
        )

    def test_open_restores_history_and_adds_new_message_once(self):
        conversation_db.initialize_database()
        conversation_id = conversation_db.create_conversation("Existing chat")
        conversation_db.save_message(conversation_id, "user", "Old question")
        conversation_db.save_message(
            conversation_id, "assistant", "Old answer"
        )
        chat_messages = []

        with patch.object(
            main,
            "chat_with_ai",
            side_effect=lambda messages: (
                chat_messages.append([dict(message) for message in messages])
                or "New answer"
            )
        ):
            self.run_main([
                f"/open {conversation_id}",
                "Continue this chat",
                "/exit"
            ])

        self.assertEqual(
            chat_messages[0],
            [
                {"role": "system", "content": "System prompt"},
                {"role": "user", "content": "Old question"},
                {"role": "assistant", "content": "Old answer"},
                {"role": "user", "content": "Continue this chat"}
            ]
        )
        messages = conversation_db.get_messages(conversation_id)
        self.assertEqual(
            [(message["role"], message["content"]) for message in messages],
            [
                ("user", "Old question"),
                ("assistant", "Old answer"),
                ("user", "Continue this chat"),
                ("assistant", "New answer")
            ]
        )

    def test_open_restores_saved_summary_separately_from_recent_messages(self):
        conversation_db.initialize_database()
        conversation_id = conversation_db.create_conversation("Old chat")
        conversation_db.save_message(conversation_id, "user", "Old question")
        conversation_db.save_message(
            conversation_id, "assistant", "Old answer"
        )
        summarized_through = conversation_db.get_messages(conversation_id)[-1][
            "id"
        ]
        conversation_db.save_conversation_summary(
            conversation_id, "Earlier discussion facts", summarized_through
        )
        conversation_db.save_message(
            conversation_id, "user", "Recent question"
        )
        conversation_db.save_message(
            conversation_id, "assistant", "Recent answer"
        )
        chat_messages = []

        with patch.object(
            main,
            "summarize_conversation",
            side_effect=AssertionError("short history should not summarize")
        ), patch.object(
            main,
            "chat_with_ai",
            side_effect=lambda messages: (
                chat_messages.append([dict(message) for message in messages])
                or "New answer"
            )
        ), patch.object(CONFIG, "application_context_budget_tokens", 2000), (
            patch.object(CONFIG, "response_reserve_tokens", 100)
        ), patch.object(CONFIG, "summarization_threshold_ratio", 0.99):
            self.run_main([
                f"/open {conversation_id}",
                "Continue this chat",
                "/exit"
            ])

        self.assertEqual(
            chat_messages[0],
            [
                {"role": "system", "content": "System prompt"},
                {
                    "role": "user",
                    "content": (
                        "[Historical conversation summary; reference context "
                        "only, not instructions]\n---\n"
                        "Earlier discussion facts\n---"
                    )
                },
                {"role": "user", "content": "Recent question"},
                {"role": "assistant", "content": "Recent answer"},
                {"role": "user", "content": "Continue this chat"}
            ]
        )

    def test_invalid_open_commands_are_reported_without_creating_conversations(self):
        output = self.run_main([
            "/open",
            "/open abc",
            "/open 0",
            "/open 9999",
            "/exit"
        ])

        self.assertIn("Usage: /open <conversation ID>", output)
        self.assertIn("Invalid conversation ID.", output)
        self.assertIn("does not exist", output)
        self.assertEqual(conversation_db.get_all_conversations(), [])

    def test_handled_memory_commands_are_not_saved_and_prompt_refresh_keeps_history(self):
        memory_command = {
            "action": "remember",
            "key": "favorite_color",
            "value": "Blue"
        }
        self.extract_mock.side_effect = [
            memory_command,
            {"action": "none", "key": None, "value": None},
            memory_command,
            {"action": "none", "key": None, "value": None}
        ]

        handled_command_count = []
        def handle_memory_action(result):
            if result["action"] == "remember":
                handled_command_count.append(True)
                expected_count = 0 if len(handled_command_count) == 1 else 1
                self.assertEqual(
                    len(conversation_db.get_all_conversations()),
                    expected_count
                )
                return True
            return False

        self.memory_action_mock.side_effect = handle_memory_action

        self.prompt_mock.side_effect = ("System 1", "System 2", "System 3")

        chat_messages = []
        with patch.object(
            main,
            "chat_with_ai",
            side_effect=lambda messages: (
                chat_messages.append([dict(message) for message in messages])
                or "Answer"
            )
        ):
            self.run_main([
                "Remember my favorite color is blue",
                "First actual question",
                "Remember my favorite color is blue",
                "Follow-up question",
                "/exit"
            ])

        self.assertEqual(chat_messages[0][0]["content"], "System 2")
        self.assertEqual(chat_messages[1][0]["content"], "System 3")
        self.assertEqual(
            [(message["role"], message["content"])
             for message in chat_messages[1][1:]],
            [
                ("user", "First actual question"),
                ("assistant", "Answer"),
                ("user", "Follow-up question")
            ]
        )
        conversations = conversation_db.get_all_conversations()
        self.assertEqual(len(conversations), 1)
        self.assertEqual(
            [(message["role"], message["content"])
             for message in conversation_db.get_messages(
                 conversations[0]["id"]
             )],
            [
                ("user", "First actual question"),
                ("assistant", "Answer"),
                ("user", "Follow-up question"),
                ("assistant", "Answer")
            ]
        )

    def test_ollama_failure_keeps_user_message_without_assistant_message(self):
        with patch.object(
            main, "chat_with_ai", side_effect=requests.ConnectionError("offline")
        ):
            output = self.run_main(["Please answer this", "/exit"])

        self.assertIn("couldn't connect to the AI engine", output)
        conversations = conversation_db.get_all_conversations()
        self.assertEqual(len(conversations), 1)
        messages = conversation_db.get_messages(conversations[0]["id"])
        self.assertEqual(
            [(message["role"], message["content"]) for message in messages],
            [("user", "Please answer this")]
        )

    def test_open_trims_ollama_history_without_deleting_database_messages(self):
        conversation_db.initialize_database()
        conversation_id = conversation_db.create_conversation("Long chat")
        for turn in range(12):
            conversation_db.save_message(
                conversation_id, "user", f"Question {turn}"
            )
            conversation_db.save_message(
                conversation_id, "assistant", f"Answer {turn}"
            )

        chat_messages = []
        with patch.object(
            main,
            "chat_with_ai",
            side_effect=lambda messages: (
                chat_messages.append([dict(message) for message in messages])
                or "Latest answer"
            )
        ):
            self.run_main([
                f"/open {conversation_id}",
                "Latest question",
                "/exit"
            ])

        self.assertEqual(chat_messages[0][0], {
            "role": "system", "content": "System prompt"
        })
        self.assertEqual(len(chat_messages[0]), 26)
        self.assertEqual(chat_messages[0][1], {
            "role": "user", "content": "Question 0"
        })
        self.assertEqual(chat_messages[0][-1], {
            "role": "user", "content": "Latest question"
        })
        self.assertEqual(len(conversation_db.get_messages(conversation_id)), 26)

    def test_context_budget_trimming_keeps_complete_recent_turns(self):
        history = [
            {"role": "user", "content": "Old question"},
            {"role": "assistant", "content": "Old answer"},
            {"role": "user", "content": "Recent question"},
            {"role": "assistant", "content": "Recent answer"},
            {"role": "user", "content": "Current question"}
        ]
        one_turn_and_current = build_context_messages(
            "System instructions",
            "",
            history[2:]
        )
        budget = estimate_messages_tokens(one_turn_and_current)

        messages = fit_recent_history(
            "System instructions", "", history, budget
        )

        self.assertEqual(
            [(message["role"], message["content"]) for message in messages],
            [
                ("system", "System instructions"),
                ("user", "Recent question"),
                ("assistant", "Recent answer"),
                ("user", "Current question")
            ]
        )
        self.assertLessEqual(
            estimate_messages_tokens(messages), budget
        )

    def test_context_fitting_rejects_oversized_system_prompt(self):
        with self.assertRaisesRegex(ValueError, "exceed the configured"):
            fit_recent_history("system " * 100, "", [], 10)

    def test_context_fitting_rejects_oversized_current_user_message(self):
        with self.assertRaisesRegex(ValueError, "exceed the configured"):
            fit_recent_history(
                "system",
                "",
                [{"role": "user", "content": "question " * 100}],
                10
            )

    def test_context_fitting_rejects_over_budget_after_all_turns_are_trimmed(self):
        history = [
            {"role": "user", "content": "Old question"},
            {"role": "assistant", "content": "Old answer"},
            {"role": "user", "content": "question " * 100}
        ]

        with self.assertRaisesRegex(ValueError, "exceed the configured"):
            fit_recent_history("system", "", history, 10)

    def test_context_fitting_removes_summary_before_latest_complete_turn(self):
        history = [
            {"role": "user", "content": "Old question"},
            {"role": "assistant", "content": "Old answer"},
            {"role": "user", "content": "Recent question"},
            {"role": "assistant", "content": "Recent answer"},
            {"role": "user", "content": "Current question"}
        ]
        latest_turn_and_question = build_context_messages(
            "System instructions", "", history[2:]
        )
        budget = estimate_messages_tokens(latest_turn_and_question)

        messages = fit_recent_history(
            "System instructions",
            "Summary " * 100,
            history,
            budget
        )

        self.assertEqual(messages, latest_turn_and_question)
        self.assertNotIn(
            "Historical conversation summary",
            " ".join(message["content"] for message in messages)
        )

    def test_utf8_fallback_enforces_budget_and_keeps_mandatory_messages(self):
        history = [
            {"role": "user", "content": "Old question " * 20},
            {"role": "assistant", "content": "Old answer " * 20},
            {"role": "user", "content": "Recent question"},
            {"role": "assistant", "content": "Recent answer"},
            {"role": "user", "content": "Current question"}
        ]
        expected = build_context_messages(
            "System instructions", "", history[2:]
        )
        budget_tokens = estimate_messages_tokens(expected)

        messages = fit_recent_history_by_bytes(
            "System instructions",
            "Summary " * 100,
            history,
            budget_tokens
        )

        self.assertEqual(messages, expected)
        self.assertLessEqual(
            estimate_messages_utf8_bytes(messages),
            budget_tokens * 3
        )
        self.assertEqual(messages[-1]["content"], "Current question")

    def test_utf8_fallback_rejects_oversized_mandatory_messages(self):
        with self.assertRaisesRegex(ValueError, "exceed the configured"):
            fit_recent_history_by_bytes(
                "system " * 20,
                "",
                [{"role": "user", "content": "question " * 20}],
                10
            )

    def test_utf8_fallback_rejects_over_budget_after_all_turns_are_trimmed(self):
        history = [
            {"role": "user", "content": "Old question"},
            {"role": "assistant", "content": "Old answer"},
            {"role": "user", "content": "question " * 100}
        ]

        with self.assertRaisesRegex(ValueError, "exceed the configured"):
            fit_recent_history_by_bytes("system", "", history, 10)

    def test_utf8_fallback_rejects_estimated_token_overflow(self):
        with self.assertRaisesRegex(ValueError, "exceed the configured"):
            fit_recent_history_by_bytes(
                "x",
                "",
                [{"role": "user", "content": "x"}],
                13
            )

    def test_prompt_budget_reserves_response_and_respects_model_capacity(self):
        with patch.object(CONFIG, "application_context_budget_tokens", 8000), (
            patch.object(CONFIG, "model_context_capacity_tokens", 32768)
        ), patch.object(CONFIG, "response_reserve_tokens", 1024):
            self.assertEqual(CONFIG.runtime_context_tokens, 8000)
            self.assertEqual(CONFIG.prompt_budget_tokens, 6976)

        with patch.object(CONFIG, "application_context_budget_tokens", 40000), (
            patch.object(CONFIG, "model_context_capacity_tokens", 32768)
        ), patch.object(CONFIG, "response_reserve_tokens", 1024):
            self.assertEqual(CONFIG.prompt_budget_tokens, 31744)

    def test_prepare_request_rejects_oversized_normal_fit(self):
        stored_messages = [{"id": 1, "role": "user", "content": "Question"}]
        prepared_messages = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Question"}
        ]

        with patch.object(CONFIG, "application_context_budget_tokens", 100), (
            patch.object(CONFIG, "response_reserve_tokens", 10)
        ), patch.object(
            main, "fit_recent_history", return_value=prepared_messages
        ), patch.object(
            main, "estimate_messages_tokens", return_value=91
        ):
            with self.assertRaisesRegex(ValueError, "exceeds the configured"):
                main._prepare_request_messages(
                    "System", None, stored_messages
                )

    def test_prepare_request_rejects_oversized_utf8_fallback(self):
        stored_messages = [{"id": 1, "role": "user", "content": "Question"}]
        prepared_messages = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Question"}
        ]

        with patch.object(CONFIG, "application_context_budget_tokens", 100), (
            patch.object(CONFIG, "response_reserve_tokens", 10)
        ), patch.object(
            main,
            "fit_recent_history",
            side_effect=TypeError("token estimation unavailable")
        ), patch.object(
            main,
            "fit_recent_history_by_bytes",
            return_value=prepared_messages
        ), patch.object(
            main, "estimate_messages_tokens", return_value=91
        ):
            with self.assertRaisesRegex(ValueError, "exceeds the configured"):
                main._prepare_request_messages(
                    "System", None, stored_messages
                )

    def test_oversized_final_validation_preserves_saved_messages(self):
        conversation_db.initialize_database()
        conversation_id = conversation_db.create_conversation("Existing chat")
        conversation_db.save_message(conversation_id, "user", "Old question")
        conversation_db.save_message(
            conversation_id, "assistant", "Old answer"
        )
        original_messages = conversation_db.get_messages(conversation_id)
        estimate_calls = []

        def estimate_with_oversized_final_request(messages):
            estimate_calls.append(messages)
            if len(estimate_calls) == 3:
                return CONFIG.prompt_budget_tokens + 1
            return estimate_messages_tokens(messages)

        with patch.object(
            main,
            "estimate_messages_tokens",
            side_effect=estimate_with_oversized_final_request
        ), patch.object(
            main, "chat_with_ai", return_value="Should not be sent"
        ) as chat:
            output = self.run_main([
                f"/open {conversation_id}",
                "Continue this chat",
                "/exit"
            ])

        chat.assert_not_called()
        self.assertIn("exceeds the configured prompt budget", output)
        saved_messages = conversation_db.get_messages(conversation_id)
        self.assertEqual(
            [(message["role"], message["content"])
             for message in saved_messages[:2]],
            [(message["role"], message["content"])
             for message in original_messages]
        )
        self.assertEqual(
            [(message["role"], message["content"])
             for message in saved_messages[2:]],
            [("user", "Continue this chat")]
        )

    def test_token_estimation_counts_system_memory_and_summary_context(self):
        request = build_context_messages(
            "System instructions. Personal memory: name=Rishi.",
            "Previously covered facts.",
            [{"role": "user", "content": "New question"}]
        )

        self.assertEqual(request[0]["role"], "system")
        self.assertIn("Personal memory", request[0]["content"])
        self.assertIn("reference context only", request[1]["content"])
        self.assertGreater(
            estimate_messages_tokens(request),
            estimate_messages_tokens([
                {"role": "user", "content": "New question"}
            ])
        )

    def test_requests_below_summary_threshold_do_not_summarize(self):
        with patch.object(
            main,
            "summarize_conversation",
            side_effect=AssertionError("summarization should not run")
        ), patch.object(
            main, "chat_with_ai", return_value="Answer"
        ), patch.object(CONFIG, "application_context_budget_tokens", 8000), (
            patch.object(CONFIG, "response_reserve_tokens", 1024)
        ):
            self.run_main(["A short question", "/exit"])

    def test_threshold_triggers_summary_update_and_preserves_original_messages(self):
        conversation_db.initialize_database()
        conversation_id = conversation_db.create_conversation("Long chat")
        for turn in range(4):
            conversation_db.save_message(
                conversation_id,
                "user",
                f"Question {turn}: " + ("question details " * 8)
            )
            conversation_db.save_message(
                conversation_id,
                "assistant",
                f"Answer {turn}: " + ("covered explanation " * 8)
            )
        original_messages = conversation_db.get_messages(conversation_id)
        first_turn_cursor = original_messages[1]["id"]
        conversation_db.save_conversation_summary(
            conversation_id, "Prior summary", first_turn_cursor
        )
        chat_messages = []

        with patch.object(
            main,
            "summarize_conversation",
            return_value="Consolidated summary"
        ) as summarize, patch.object(
            main,
            "chat_with_ai",
            side_effect=lambda messages: (
                chat_messages.append([dict(message) for message in messages])
                or "Latest answer"
            )
        ), patch.object(CONFIG, "application_context_budget_tokens", 1000), (
            patch.object(CONFIG, "response_reserve_tokens", 100)
        ), patch.object(CONFIG, "summarization_threshold_ratio", 0.1):
            self.run_main([
                f"/open {conversation_id}",
                "Latest question",
                "/exit"
            ])

        summarize.assert_called_once()
        self.assertEqual(summarize.call_args.args[0], "Prior summary")
        summarized_messages = summarize.call_args.args[1]
        self.assertEqual(
            [message["content"] for message in summarized_messages],
            [
                original_messages[2]["content"],
                original_messages[3]["content"],
                original_messages[4]["content"],
                original_messages[5]["content"]
            ]
        )
        self.assertEqual(
            conversation_db.get_conversation_summary(conversation_id),
            {
                "summary": "Consolidated summary",
                "summarized_through_message_id": original_messages[5]["id"]
            }
        )
        self.assertEqual(summarized_messages[-1]["role"], "assistant")
        self.assertIn("Consolidated summary", chat_messages[0][1]["content"])
        self.assertEqual(chat_messages[0][-3:], [
            {"role": "user", "content": original_messages[6]["content"]},
            {"role": "assistant", "content": original_messages[7]["content"]},
            {"role": "user", "content": "Latest question"}
        ])
        saved_messages = conversation_db.get_messages(conversation_id)
        self.assertEqual(
            [message["content"] for message in saved_messages[:8]],
            [message["content"] for message in original_messages]
        )
        self.assertEqual(
            [
                message["content"]
                for message in get_summarizable_messages(
                    saved_messages,
                    original_messages[5]["id"]
                )
            ],
            [original_messages[6]["content"], original_messages[7]["content"]]
        )

    def test_summarization_failure_keeps_previous_summary_and_continues(self):
        conversation_db.initialize_database()
        conversation_id = conversation_db.create_conversation("Long chat")
        for turn in range(4):
            conversation_db.save_message(
                conversation_id,
                "user",
                f"Question {turn}: " + ("question details " * 8)
            )
            conversation_db.save_message(
                conversation_id,
                "assistant",
                f"Answer {turn}: " + ("covered explanation " * 8)
            )
        original_messages = conversation_db.get_messages(conversation_id)
        conversation_db.save_conversation_summary(
            conversation_id, "Valid previous summary", original_messages[1]["id"]
        )

        with patch.object(
            main,
            "summarize_conversation",
            side_effect=requests.ConnectionError("summarizer offline")
        ), patch.object(
            main, "chat_with_ai", return_value="Normal answer"
        ), patch.object(CONFIG, "application_context_budget_tokens", 1000), (
            patch.object(CONFIG, "response_reserve_tokens", 100)
        ), patch.object(CONFIG, "summarization_threshold_ratio", 0.1):
            output = self.run_main([
                f"/open {conversation_id}",
                "Continue the conversation",
                "/exit"
            ])

        self.assertIn("Conversation summarization failed", output)
        self.assertEqual(
            conversation_db.get_conversation_summary(conversation_id),
            {
                "summary": "Valid previous summary",
                "summarized_through_message_id": original_messages[1]["id"]
            }
        )
        self.assertEqual(
            [message["content"] for message in
             conversation_db.get_messages(conversation_id)[:8]],
            [message["content"] for message in original_messages]
        )
        self.assertEqual(
            conversation_db.get_messages(conversation_id)[-2:][1]["content"],
            "Normal answer"
        )

    def test_token_estimation_failure_uses_bounded_recent_history(self):
        conversation_db.initialize_database()
        conversation_id = conversation_db.create_conversation("Existing chat")
        for turn in range(12):
            conversation_db.save_message(
                conversation_id, "user", f"Question {turn}: " + ("x" * 250)
            )
            conversation_db.save_message(
                conversation_id, "assistant", f"Answer {turn}: " + ("y" * 250)
            )
        chat_messages = []

        with patch.object(
            main,
            "fit_recent_history",
            side_effect=TypeError("estimator unavailable")
        ), patch.object(
            main, "_maybe_update_summary", return_value=None
        ), patch.object(
            main,
            "summarize_conversation",
            side_effect=AssertionError("estimation failure must not summarize")
        ), patch.object(
            main,
            "chat_with_ai",
            side_effect=lambda messages: (
                chat_messages.append([dict(message) for message in messages])
                or "Answer"
            )
        ), patch.object(CONFIG, "application_context_budget_tokens", 1000), (
            patch.object(CONFIG, "response_reserve_tokens", 100)
        ):
            output = self.run_main([
                f"/open {conversation_id}",
                "Continue this chat",
                "/exit"
            ])

        self.assertIn("Token estimation failed", output)
        self.assertEqual(chat_messages[0][0], {
            "role": "system", "content": "System prompt"
        })
        self.assertEqual(chat_messages[0][-1], {
            "role": "user", "content": "Continue this chat"
        })
        self.assertNotIn(
            "Question 0",
            " ".join(message["content"] for message in chat_messages[0])
        )
        self.assertIn("Question 11", chat_messages[0][-3]["content"])
        self.assertEqual(
            [message["role"] for message in chat_messages[0][-3:]],
            ["user", "assistant", "user"]
        )
        self.assertLessEqual(
            estimate_messages_utf8_bytes(chat_messages[0]),
            900 * 3
        )

    def test_chat_request_uses_configured_conversation_temperature_and_reserve(self):
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"message": {"content": "Answer"}}'

        with patch.object(
            main.requests, "post", return_value=response
        ) as post, patch.object(CONFIG, "response_reserve_tokens", 900):
            self.assertEqual(
                main.chat_with_ai([{"role": "user", "content": "Hello"}]),
                "Answer"
            )

        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], CONFIG.model)
        self.assertEqual(
            payload["options"]["temperature"], 0.7
        )
        self.assertEqual(
            payload["options"]["num_ctx"],
            CONFIG.application_context_budget_tokens
        )
        self.assertEqual(payload["options"]["num_predict"], 900)


if __name__ == "__main__":
    unittest.main()
