from src.chat_service import ChatService


def test_demo_mode_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    service = ChatService("test-model")
    reply = service.respond("I had a hard day", [])
    assert "Demo mode" in reply
    assert service.is_configured is False

