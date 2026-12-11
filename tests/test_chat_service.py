"""Live integration tests for ChatService using the configured Groq provider."""

import pytest

from backend.core.config import get_settings
from backend.prompts.roles import SystemRole
from backend.schemas.chat import ChatMessageItem, ChatRequest
from backend.services.chat_service import ChatService


@pytest.fixture(scope="module")
def chat_service() -> ChatService:
    settings = get_settings()
    if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value().strip():
        pytest.fail("GROQ_API_KEY must be configured in .env to run live Groq tests.")
    return ChatService(settings=settings)


def test_chat_service_single_turn_groq(chat_service: ChatService) -> None:
    response = chat_service.complete(
        ChatRequest(
            message="Reply with exactly the two letters: OK",
            role=SystemRole.CONCISE_ADVISOR,
            temperature=0.0,
            max_tokens=64,
        )
    )

    settings = get_settings()
    assert response.provider == "groq"
    assert response.model in {
        settings.orbit_default_model,
        settings.orbit_fallback_model,
        settings.orbit_secondary_fallback_model,
    }
    assert response.role == SystemRole.CONCISE_ADVISOR
    assert len(response.reply.strip()) > 0
    assert response.usage.total_tokens > 0


def test_chat_service_preserves_caller_history(chat_service: ChatService) -> None:
    response = chat_service.complete(
        ChatRequest(
            message="What is my project code name?",
            history=[
                ChatMessageItem(role="user", content="My project code name is ORBIT-ALPHA."),
                ChatMessageItem(role="assistant", content="Understood, your project code name is ORBIT-ALPHA."),
            ],
            temperature=0.0,
            max_tokens=64,
        )
    )

    assert "ORBIT-ALPHA" in response.reply.replace("\u2011", "-")
