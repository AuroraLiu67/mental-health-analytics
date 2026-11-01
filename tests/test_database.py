from src.database import Database


def test_database_round_trip(tmp_path) -> None:
    database = Database(tmp_path / "test.db")
    database.initialize()
    session_id = database.create_session("anonymous-test-user")
    message_id = database.add_message(session_id, "user", "I feel nervous.")
    database.add_emotion_record(
        message_id,
        {"positive": 0.0, "neutral": 0.5, "negative": 0.5, "compound": -0.4},
        "fear",
        {"fear": 0.8, "neutral": 0.2},
        "test-model",
    )

    messages = database.list_messages(session_id)
    assert len(messages) == 1
    assert messages[0]["content"] == "I feel nervous."


def test_feedback_export_and_delete(tmp_path) -> None:
    database = Database(tmp_path / "test.db")
    database.initialize()
    session_id = database.create_session("user-to-delete")
    message_id = database.add_message(session_id, "assistant", "A supportive reply")
    database.add_feedback(message_id, explicit_rating=1)

    exported = database.export_user_csv("user-to-delete")
    assert "explicit_rating" in exported
    assert "A supportive reply" in exported
    assert exported.rstrip().endswith(",1")

    assert database.delete_user_data("user-to-delete") == 1
    assert database.list_messages(session_id) == []


def test_emotion_records_are_scoped_to_user(tmp_path) -> None:
    database = Database(tmp_path / "test.db")
    database.initialize()
    session_id = database.create_session("analytics-user")
    message_id = database.add_message(session_id, "user", "I feel calm.")
    database.add_emotion_record(
        message_id,
        {"compound": 0.5},
        "joy",
        {"joy": 0.75, "neutral": 0.25},
        "test-model",
    )

    records = database.list_emotion_records("analytics-user", days=30)
    assert len(records) == 1
    assert records[0]["emotion_scores"]["joy"] == 0.75
    assert database.list_emotion_records("someone-else", days=30) == []

