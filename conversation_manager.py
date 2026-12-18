import conversation_db


class ConversationManager:
    def __init__(self):
        conversation_db.initialize_database()
        self.active_conversation_id = None

    def start_new_conversation(self, title="New Conversation"):
        self.active_conversation_id = conversation_db.create_conversation(title)
        return self.active_conversation_id

    def save_user_message(self, content):
        if self.active_conversation_id is None:
            raise RuntimeError(
                "There is no active conversation. Start or switch to one first."
            )

        conversation_db.save_message(
            self.active_conversation_id, "user", content
        )

    def save_assistant_message(self, content):
        if self.active_conversation_id is None:
            raise RuntimeError(
                "There is no active conversation. Start or switch to one first."
            )

        conversation_db.save_message(
            self.active_conversation_id, "assistant", content
        )

    def get_active_messages(self):
        if self.active_conversation_id is None:
            return []

        return conversation_db.get_messages(self.active_conversation_id)

    def get_active_summary(self):
        if self.active_conversation_id is None:
            return None
        return conversation_db.get_conversation_summary(
            self.active_conversation_id
        )

    def save_active_summary(self, summary, summarized_through_message_id):
        if self.active_conversation_id is None:
            raise RuntimeError(
                "There is no active conversation. Start or switch to one first."
            )
        conversation_db.save_conversation_summary(
            self.active_conversation_id,
            summary,
            summarized_through_message_id
        )

    def list_conversations(self):
        return conversation_db.get_all_conversations()

    def switch_conversation(self, conversation_id):
        messages = conversation_db.get_messages(conversation_id)
        self.active_conversation_id = conversation_id
        return messages

    def delete_conversation(self, conversation_id):
        conversation_db.delete_conversation(conversation_id)

        if self.active_conversation_id == conversation_id:
            self.active_conversation_id = None
