from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import conversation_db


class ConversationDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

        self.database_path = (
            Path(self.temporary_directory.name) / "memory" / "test.sqlite"
        )
        database_path_patch = patch.object(
            conversation_db, "DATABASE_PATH", self.database_path
        )
        database_path_patch.start()
        self.addCleanup(database_path_patch.stop)

        conversation_db.initialize_database()

    def test_create_conversation_returns_generated_id(self):
        conversation_id = conversation_db.create_conversation("First chat")

        self.assertIsInstance(conversation_id, int)
        self.assertEqual(
            conversation_db.get_all_conversations()[0]["title"],
            "First chat"
        )

    def test_save_and_retrieve_messages_in_chronological_order(self):
        conversation_id = conversation_db.create_conversation("A chat")
        with closing(conversation_db._connect()) as connection:
            with connection:
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    ("2000-01-01 00:00:00", conversation_id)
                )

        conversation_db.save_message(
            conversation_id, "user", "Hello, JARVIS."
        )
        conversation_db.save_message(
            conversation_id, "assistant", "Hello!"
        )

        messages = conversation_db.get_messages(conversation_id)
        self.assertEqual(
            [message["role"] for message in messages],
            ["user", "assistant"]
        )
        self.assertEqual(
            [message["content"] for message in messages],
            ["Hello, JARVIS.", "Hello!"]
        )
        self.assertTrue(all(message["id"] for message in messages))
        self.assertTrue(all(message["created_at"] for message in messages))
        self.assertNotEqual(
            conversation_db.get_all_conversations()[0]["updated_at"],
            "2000-01-01 00:00:00"
        )

    def test_get_all_conversations_sorts_by_updated_at_descending(self):
        older_id = conversation_db.create_conversation("Older")
        newer_id = conversation_db.create_conversation("Newer")

        with closing(conversation_db._connect()) as connection:
            with connection:
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    ("2024-01-01 00:00:00", older_id)
                )
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    ("2025-01-01 00:00:00", newer_id)
                )

        conversations = conversation_db.get_all_conversations()
        self.assertEqual(
            [conversation["id"] for conversation in conversations],
            [newer_id, older_id]
        )
        self.assertEqual(
            set(conversations[0]),
            {"id", "title", "started_at", "updated_at"}
        )

    def test_delete_conversation_cascades_to_messages_and_summary(self):
        conversation_id = conversation_db.create_conversation("Delete me")
        conversation_db.save_message(
            conversation_id, "user", "Temporary test message"
        )
        with closing(conversation_db._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO conversation_summaries
                        (conversation_id, summary)
                    VALUES (?, ?)
                    """,
                    (conversation_id, "Temporary test summary")
                )

        conversation_db.delete_conversation(conversation_id)

        with closing(conversation_db._connect()) as connection:
            self.assertIsNone(
                connection.execute(
                    "SELECT 1 FROM conversations WHERE id = ?",
                    (conversation_id,)
                ).fetchone()
            )
            self.assertIsNone(
                connection.execute(
                    "SELECT 1 FROM messages WHERE conversation_id = ?",
                    (conversation_id,)
                ).fetchone()
            )
            self.assertIsNone(
                connection.execute(
                    """
                    SELECT 1 FROM conversation_summaries
                    WHERE conversation_id = ?
                    """,
                    (conversation_id,)
                ).fetchone()
            )

    def test_summary_is_saved_with_its_message_cursor(self):
        conversation_id = conversation_db.create_conversation("Summarized")
        conversation_db.save_message(conversation_id, "user", "Question")
        message_id = conversation_db.get_messages(conversation_id)[0]["id"]

        conversation_db.save_conversation_summary(
            conversation_id, "Factual summary", message_id
        )
        self.assertEqual(
            conversation_db.get_conversation_summary(conversation_id),
            {
                "summary": "Factual summary",
                "summarized_through_message_id": message_id
            }
        )

        conversation_db.save_conversation_summary(
            conversation_id, "Updated summary", message_id
        )
        self.assertEqual(
            conversation_db.get_conversation_summary(conversation_id)[
                "summary"
            ],
            "Updated summary"
        )

    def test_initialize_migrates_existing_summary_table(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "legacy.sqlite"
            with sqlite3.connect(database_path) as connection:
                connection.execute(
                    """
                    CREATE TABLE conversation_summaries (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id INTEGER NOT NULL UNIQUE,
                        summary TEXT NOT NULL,
                        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )

            with patch.object(conversation_db, "DATABASE_PATH", database_path):
                conversation_db.initialize_database()
                with closing(conversation_db._connect()) as connection:
                    columns = {
                        row[1] for row in connection.execute(
                            "PRAGMA table_info(conversation_summaries)"
                        )
                    }

            self.assertIn("summarized_through_message_id", columns)

    def test_rejects_invalid_role(self):
        conversation_id = conversation_db.create_conversation("A chat")

        with self.assertRaisesRegex(ValueError, "role must be"):
            conversation_db.save_message(
                conversation_id, "system", "Not allowed"
            )

    def test_missing_conversation_ids_raise_lookup_error(self):
        missing_id = 9999
        operations = (
            lambda: conversation_db.save_message(
                missing_id, "user", "No conversation"
            ),
            lambda: conversation_db.get_messages(missing_id),
            lambda: conversation_db.delete_conversation(missing_id)
        )

        for operation in operations:
            with self.subTest(operation=operation):
                with self.assertRaisesRegex(
                    LookupError, "does not exist"
                ):
                    operation()

    def test_rejects_invalid_title_and_conversation_id(self):
        with self.assertRaisesRegex(ValueError, "title must be"):
            conversation_db.create_conversation(" ")

        with self.assertRaisesRegex(ValueError, "positive integer"):
            conversation_db.get_messages(True)


if __name__ == "__main__":
    unittest.main()
