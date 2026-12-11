"""Pydantic schemas for short-term thread persistence and long-term user memory."""

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

MemoryCategory = Literal["preference", "project", "decision", "fact", "task"]


class ThreadRecord(BaseModel):
    """Metadata record for a persisted user conversation/workflow thread."""

    thread_id: str
    user_id: str
    session_id: str
    title: str = "New Conversation"
    is_active: bool = False
    summary: str | None = None
    message_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ThreadHistoryMessage(BaseModel):
    """Single message reconstructed from a persisted LangGraph checkpoint."""

    role: str
    content: str


class ThreadHistoryResponse(BaseModel):
    """Full persisted conversation history retrieved from checkpointer + thread metadata."""

    thread: ThreadRecord
    messages: list[ThreadHistoryMessage] = Field(default_factory=list)


class LongTermMemoryRecord(BaseModel):
    """Durable user-scoped memory item stored separately from short-term turn state."""

    memory_id: str = Field(default_factory=lambda: f"mem_{uuid4().hex[:12]}")
    user_id: str
    category: MemoryCategory = "fact"
    content: str = Field(..., min_length=1, max_length=2000)
    importance: float = Field(default=0.7, ge=0.0, le=1.0)
    source_thread_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CreateMemoryRequest(BaseModel):
    """Request to explicitly store or upsert a long-term memory item."""

    user_id: str = Field(..., min_length=1, max_length=128)
    category: MemoryCategory = "fact"
    content: str = Field(..., min_length=1, max_length=2000)
    importance: float = Field(default=0.7, ge=0.0, le=1.0)
    source_thread_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class UpdateMemoryRequest(BaseModel):
    """Request to update a user-owned long-term memory item."""

    user_id: str = Field(..., min_length=1, max_length=128)
    content: str | None = Field(default=None, min_length=1, max_length=2000)
    category: MemoryCategory | None = None
    importance: float | None = Field(default=None, ge=0.0, le=1.0)


class MemorySearchRequest(BaseModel):
    """Semantic + lexical relevance search over user-owned long-term memories."""

    user_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_score: float = Field(default=0.15, ge=0.0, le=1.0)
    category: MemoryCategory | None = None


class MemorySearchHit(BaseModel):
    """Long-term memory item scored for relevance to a query."""

    memory: LongTermMemoryRecord
    relevance_score: float = Field(..., ge=0.0, le=1.0)
