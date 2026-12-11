"""Session-based conversation endpoints including SSE streaming and summarization."""

import json

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse

from backend.api.dependencies import get_conversation_manager
from backend.schemas.conversation import (
    ConversationTurnRequest,
    ConversationTurnResponse,
    CreateSessionRequest,
    SessionDetailResponse,
    SessionSummaryResponse,
    SummarizeResponse,
)
from backend.services.conversation_manager import ConversationManager

router = APIRouter(prefix="/api/v1/conversations", tags=["Conversations"])


@router.post("", response_model=SessionSummaryResponse, status_code=201)
def create_conversation_session(
    request: CreateSessionRequest,
    manager: ConversationManager = Depends(get_conversation_manager),
) -> SessionSummaryResponse:
    """Create a new user-scoped conversation session."""
    return manager.create_session(request)


@router.get("", response_model=list[SessionSummaryResponse])
def list_conversation_sessions(
    user_id: str = Query(..., min_length=1, max_length=128),
    manager: ConversationManager = Depends(get_conversation_manager),
) -> list[SessionSummaryResponse]:
    """List all conversation sessions owned by the given user_id."""
    return manager.list_sessions(user_id)


@router.get("/{session_id}", response_model=SessionDetailResponse)
def get_conversation_session(
    session_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    manager: ConversationManager = Depends(get_conversation_manager),
) -> SessionDetailResponse:
    """Inspect active messages, archived history, rolling summary, and usage."""
    return manager.get_session_detail(user_id, session_id)


@router.delete("/{session_id}", status_code=204)
def delete_conversation_session(
    session_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    manager: ConversationManager = Depends(get_conversation_manager),
) -> None:
    """Delete a user-owned conversation session."""
    manager.delete_session(user_id, session_id)


@router.post("/{session_id}/messages", response_model=ConversationTurnResponse)
def send_conversation_message(
    session_id: str,
    request: ConversationTurnRequest,
    manager: ConversationManager = Depends(get_conversation_manager),
) -> ConversationTurnResponse:
    """Send a turn to a session and receive a complete response with usage stats."""
    return manager.run_turn(session_id, request)


@router.post("/{session_id}/stream")
def stream_conversation_message(
    session_id: str,
    request: ConversationTurnRequest,
    manager: ConversationManager = Depends(get_conversation_manager),
) -> StreamingResponse:
    """Send a turn to a session and stream Server-Sent Events (meta, delta, done)."""

    def event_stream():
        for event in manager.stream_turn(session_id, request):
            yield f"event: {event.event}\ndata: {json.dumps(event.data)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/{session_id}/summarize", response_model=SummarizeResponse)
def summarize_conversation_session(
    session_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    keep_messages: int | None = Query(default=None, ge=1, le=50),
    manager: ConversationManager = Depends(get_conversation_manager),
) -> SummarizeResponse:
    """Trigger rolling summarization of older turns in a session."""
    return manager.summarize_session(user_id, session_id, keep_messages=keep_messages)
