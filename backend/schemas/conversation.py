"""Pydantic schemas for session-based conversations, streaming, and usage reporting."""

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from backend.core.token_tracker import SessionUsageSummary
from backend.prompts.roles import SystemRole
from backend.schemas.chat import TokenUsage


class StoredMessage(BaseModel):
    """Single persisted turn message within a conversation session."""

    message_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    role: Literal["user", "assistant"]
    content: str
    token_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CreateSessionRequest(BaseModel):
    """Payload for creating a new isolated conversation session."""

    user_id: str = Field(..., min_length=1, max_length=128)
    title: str | None = Field(default=None, max_length=200)
    role: SystemRole = SystemRole.ORBIT_ASSISTANT
    system_prompt: str | None = Field(default=None, max_length=8000)
    provider: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=128)


class ConversationTurnRequest(BaseModel):
    """Payload for sending a message inside an existing or auto-created session."""

    user_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=32000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    model: str | None = Field(default=None, max_length=128)
    provider: str | None = Field(default=None, max_length=64)


class ConversationTurnResponse(BaseModel):
    """Response for a single session turn including cumulative usage and summary flags."""

    session_id: str
    user_id: str
    reply: str
    provider: str
    model: str
    role: SystemRole
    turn_usage: TokenUsage
    turn_cost_usd: float
    session_usage: SessionUsageSummary
    summarized: bool = False
    active_message_count: int
    archived_message_count: int


class SessionSummaryResponse(BaseModel):
    """Lightweight session listing item."""

    session_id: str
    user_id: str
    title: str
    role: SystemRole
    provider: str
    model: str
    active_message_count: int
    archived_message_count: int
    has_summary: bool
    usage: SessionUsageSummary
    updated_at: datetime


class SessionDetailResponse(SessionSummaryResponse):
    """Full inspection view separating active context from archived history and rolling summary."""

    rolling_summary: str | None = None
    active_messages: list[StoredMessage] = Field(default_factory=list)
    archived_messages: list[StoredMessage] = Field(default_factory=list)


class SummarizeResponse(BaseModel):
    """Result returned when summarizing a conversation session."""

    session_id: str
    user_id: str
    summarized: bool
    archived_added: int
    rolling_summary: str | None
    usage: SessionUsageSummary


class StreamEvent(BaseModel):
    """Structured SSE event emitted during streaming conversation turns."""

    event: Literal["meta", "delta", "done", "error"]
    data: dict[str, Any]
