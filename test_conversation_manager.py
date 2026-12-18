from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import conversation_db
from conversation_manager import ConversationManager


class ConversationManagerTests(unittest.TestCase):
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

        self.manager = ConversationManager()

    def test_constructor_initializes_database_without_starting_conversation(self):
        self.assertIsNone(self.manager.active_conversation_id)
        self.assertEqual(self.manager.list_conversations(), [])
        self.assertEqual(self.manager.get_active_messages(), [])

    def test_start_new_conversation_sets_active_id_and_uses_default_title(self):
        first_id = self.manager.start_new_conversation("Planning")
        second_id = self.manager.start_new_conversation()

        self.assertEqual(self.manager.active_conversation_id, second_id)
        conversations = self.manager.list_conversations()
        titles_by_id = {
            conversation["id"]: conversation["title"]
            for conversation in conversations
        }
        self.assertEqual(titles_by_id[first_id], "Planning")
        self.assertEqual(titles_by_id[second_id], "New Conversation")
        self.assertTrue(
            {"id", "title", "started_at", "updated_at"}
            <= set(conversations[0])
        )

    def test_save_messages_and_get_active_messages(self):
        conversation_id = self.manager.start_new_conversation("Chat")

        self.manager.save_user_message("Hello")
        self.manager.save_assistant_message("Hi there")

        messages = self.manager.get_active_messages()
        self.assertEqual(
            [(message["role"], message["content"]) for message in messages],
            [("user", "Hello"), ("assistant", "Hi there")]
        )
        self.assertEqual(
            self.manager.active_conversation_id, conversation_id
        )

    def test_active_summary_can_be_saved_and_restored(self):
        conversation_id = self.manager.start_new_conversation("Summarized")
        self.manager.save_user_message("Question")
        message_id = self.manager.get_active_messages()[0]["id"]

        self.assertIsNone(self.manager.get_active_summary())
        self.manager.save_active_summary("Factual summary", message_id)

        self.assertEqual(
            self.manager.get_active_summary(),
            {
                "summary": "Factual summary",
                "summarized_through_message_id": message_id
            }
        )
        self.assertEqual(self.manager.active_conversation_id, conversation_id)

    def test_saving_without_active_conversation_raises_clear_error(self):
        for save_message in (
            self.manager.save_user_message,
            self.manager.save_assistant_message
        ):
            with self.subTest(method=save_message.__name__):
                with self.assertRaisesRegex(
                    RuntimeError, "no active conversation"
                ):
                    save_message("Message")

    def test_switch_conversation_returns_its_messages_and_sets_active(self):
        first_id = self.manager.start_new_conversation("First")
        self.manager.save_user_message("First conversation")
        second_id = self.manager.start_new_conversation("Second")
        self.manager.save_user_message("Second conversation")

        messages = self.manager.switch_conversation(first_id)

        self.assertEqual(self.manager.active_conversation_id, first_id)
        self.assertEqual(
            [message["content"] for message in messages],
            ["First conversation"]
        )
        self.assertEqual(
            [message["content"] for message in self.manager.get_active_messages()],
            ["First conversation"]
        )
        self.assertNotEqual(first_id, second_id)

    def test_switching_or_deleting_missing_conversation_raises_lookup_error(self):
        self.manager.start_new_conversation("Keep active")
        active_id = self.manager.active_conversation_id

        with self.assertRaises(LookupError):
            self.manager.switch_conversation(9999)
        with self.assertRaises(LookupError):
            self.manager.delete_conversation(9999)

        self.assertEqual(self.manager.active_conversation_id, active_id)

    def test_invalid_conversation_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.switch_conversation("not an id")
        with self.assertRaises(ValueError):
            self.manager.delete_conversation(0)

    def test_delete_active_conversation_clears_active_without_replacing_it(self):
        first_id = self.manager.start_new_conversation("Keep")
        second_id = self.manager.start_new_conversation("Delete")
        self.manager.delete_conversation(second_id)

        self.assertIsNone(self.manager.active_conversation_id)
        self.assertEqual(self.manager.get_active_messages(), [])
        self.assertEqual(
            [conversation["id"] for conversation in self.manager.list_conversations()],
            [first_id]
        )

    def test_deleting_inactive_conversation_keeps_active_conversation(self):
        first_id = self.manager.start_new_conversation("Delete")
        active_id = self.manager.start_new_conversation("Keep active")

        self.manager.delete_conversation(first_id)

        self.assertEqual(self.manager.active_conversation_id, active_id)
        self.assertEqual(
            [conversation["id"] for conversation in self.manager.list_conversations()],
            [active_id]
        )


if __name__ == "__main__":
    unittest.main()
