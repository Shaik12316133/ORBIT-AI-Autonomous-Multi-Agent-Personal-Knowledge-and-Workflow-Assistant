"""Tests for ConversationManager: sliding window, isolation, streaming, and summarization."""

import pytest

from backend.core.config import get_settings
from backend.core.exceptions import SessionNotFoundError, TokenBudgetExceededError
from backend.schemas.conversation import (
    ConversationTurnRequest,
    CreateSessionRequest,
    StoredMessage,
)
from backend.services.conversation_manager import ConversationManager


def test_session_user_isolation() -> None:
    manager = ConversationManager(settings=get_settings())
    created = manager.create_session(
        CreateSessionRequest(user_id="alice", title="Alice Project")
    )

    assert len(manager.list_sessions("alice")) == 1
    assert len(manager.list_sessions("bob")) == 0

    with pytest.raises(SessionNotFoundError):
        manager.get_session_detail("bob", created.session_id)

    with pytest.raises(SessionNotFoundError):
        manager.delete_session("bob", created.session_id)


def test_sliding_window_and_context_limit_trimming() -> None:
    manager = ConversationManager(settings=get_settings())
    session = manager.get_or_create_session("alice", "win-test")
    session.rolling_summary = "User is building ORBIT AI."
    for idx in range(10):
        role = "user" if idx % 2 == 0 else "assistant"
        session.active_messages.append(
            StoredMessage(
                role=role,
                content=f"Turn message number {idx} " + ("detail " * 25),
            )
        )

    trimmed = manager.build_context_messages(
        session,
        model_name=session.model,
        reserved_output_tokens=200,
        max_window_messages=6,
        context_window_limit=350,
    )
    # System prompt (including rolling summary) + trimmed tail
    assert trimmed[0].type == "system"
    assert "<earlier_conversation_summary>" in trimmed[0].content
    assert "ORBIT AI" in trimmed[0].content
    assert len(trimmed) < 7  # strictly bounded below window_cap + system
    assert "Turn message number 9" in trimmed[-1].content


def test_session_token_budget_enforced() -> None:
    settings = get_settings().model_copy(update={"orbit_session_token_budget": 100})
    manager = ConversationManager(settings=settings)
    session = manager.get_or_create_session("alice", "budget-test")
    session.usage.record_usage(80, 30, 0.001)

    with pytest.raises(TokenBudgetExceededError):
        manager.run_turn(
            "budget-test",
            ConversationTurnRequest(user_id="alice", message="Hello"),
        )


def test_live_streaming_history_and_rolling_summarization() -> None:
    manager = ConversationManager(settings=get_settings())
    summary = manager.create_session(
        CreateSessionRequest(user_id="alice", title="Live Memory Test")
    )
    sid = summary.session_id

    # Turn 1 via SSE-style stream_turn
    events = list(
        manager.stream_turn(
            sid,
            ConversationTurnRequest(
                user_id="alice",
                message="My secret code word is NEBULA-42. Please acknowledge.",
                temperature=0.0,
                max_tokens=256,
            ),
        )
    )
    event_types = [e.event for e in events]
    assert event_types[0] == "meta"
    assert "delta" in event_types
    assert event_types[-1] == "done"
    assert events[-1].data["session_usage"]["turn_count"] == 1

    # Turn 2 checks multi-turn recall
    resp2 = manager.run_turn(
        sid,
        ConversationTurnRequest(
            user_id="alice",
            message="What was the secret code word I just shared? State the code word.",
            temperature=0.0,
            max_tokens=256,
        ),
    )
    assert "NEBULA-42" in resp2.reply.replace("\u2011", "-")
    assert resp2.active_message_count == 4

    # Turn 3 adds enough messages to test summarization keeping last 2 verbatim
    manager.run_turn(
        sid,
        ConversationTurnRequest(
            user_id="alice",
            message="Reply with the single word: ACK",
            temperature=0.0,
            max_tokens=256,
        ),
    )

    sum_res = manager.summarize_session("alice", sid, keep_messages=2)
    assert sum_res.summarized is True
    assert sum_res.archived_added == 4
    assert sum_res.rolling_summary is not None
    normalized_summary = sum_res.rolling_summary.replace("\u2011", "-")
    assert "NEBULA-42" in normalized_summary
    assert sum_res.usage.summarization_count == 1

    detail = manager.get_session_detail("alice", sid)
    assert len(detail.active_messages) == 2
    assert len(detail.archived_messages) == 4


def test_cli_loop_helper_live_groq() -> None:
    manager = ConversationManager(settings=get_settings())
    inputs = iter(["Reply with only the word PING", "q"])
    outputs: list[str] = []

    detail = manager.run_cli_loop(
        user_id="cli_tester",
        session_id="cli-1",
        input_fn=lambda _: next(inputs),
        output_fn=outputs.append,
    )
    assert len(outputs) == 1
    assert detail.usage.turn_count == 1
