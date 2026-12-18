from contextlib import closing
from pathlib import Path
import sqlite3


DATABASE_PATH = Path(__file__).resolve().parent / "memory" / "conversations.db"


def _connect():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with closing(_connect()) as connection:
        with connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    started_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS conversation_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL UNIQUE,
                    summary TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_created_id
                    ON messages (conversation_id, created_at, id);
                """
            )


def _validate_conversation_id(conversation_id):
    if (
        isinstance(conversation_id, bool)
        or not isinstance(conversation_id, int)
        or conversation_id <= 0
    ):
        raise ValueError("conversation_id must be a positive integer.")


def _require_conversation(connection, conversation_id):
    conversation = connection.execute(
        "SELECT 1 FROM conversations WHERE id = ?",
        (conversation_id,)
    ).fetchone()

    if conversation is None:
        raise LookupError(f"Conversation {conversation_id} does not exist.")


def create_conversation(title):
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string.")

    with closing(_connect()) as connection:
        with connection:
            cursor = connection.execute(
                "INSERT INTO conversations (title) VALUES (?)",
                (title,)
            )
            return cursor.lastrowid


def save_message(conversation_id, role, content):
    _validate_conversation_id(conversation_id)

    if role not in ("user", "assistant"):
        raise ValueError("role must be 'user' or 'assistant'.")
    if not isinstance(content, str):
        raise ValueError("content must be a string.")

    with closing(_connect()) as connection:
        with connection:
            _require_conversation(connection, conversation_id)
            connection.execute(
                """
                INSERT INTO messages (conversation_id, role, content)
                VALUES (?, ?, ?)
                """,
                (conversation_id, role, content)
            )
            connection.execute(
                """
                UPDATE conversations
                SET updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (conversation_id,)
            )


def get_messages(conversation_id):
    _validate_conversation_id(conversation_id)

    with closing(_connect()) as connection:
        with connection:
            _require_conversation(connection, conversation_id)
            rows = connection.execute(
                """
                SELECT id, role, content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, id ASC
                """,
                (conversation_id,)
            ).fetchall()

    return [
        {
            "id": row[0],
            "role": row[1],
            "content": row[2],
            "created_at": row[3]
        }
        for row in rows
    ]


def get_all_conversations():
    with closing(_connect()) as connection:
        with connection:
            rows = connection.execute(
                """
                SELECT id, title, started_at, updated_at
                FROM conversations
                ORDER BY updated_at DESC, id DESC
                """
            ).fetchall()

    return [
        {
            "id": row[0],
            "title": row[1],
            "started_at": row[2],
            "updated_at": row[3]
        }
        for row in rows
    ]


def delete_conversation(conversation_id):
    _validate_conversation_id(conversation_id)

    with closing(_connect()) as connection:
        with connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,)
            )
            if cursor.rowcount == 0:
                raise LookupError(
                    f"Conversation {conversation_id} does not exist."
                )
