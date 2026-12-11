"""Pydantic schemas for specialist tool-using agents, tool execution traces, and tasks."""

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

ReasoningEffort = Literal["auto", "low", "medium", "high"]


class ToolExecutionRecord(BaseModel):
    """Telemetry record for a single tool invocation by an agent."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal["success", "failed"]
    attempts: int = Field(default=1, ge=1)
    duration_ms: float = Field(default=0.0, ge=0.0)
    output_preview: str = ""
    error: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentResult(BaseModel):
    """Uniform structured output contract returned by every ORBIT specialist agent."""

    agent_name: str
    status: Literal["completed", "awaiting_approval", "needs_clarification", "failed"]
    summary: str
    findings: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    requires_approval: bool = False
    next_action: str | None = None
    tool_executions: list[ToolExecutionRecord] = Field(default_factory=list)
    model_used: str = ""
    fallback_used: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentRunRequest(BaseModel):
    """Input contract to invoke any specialist agent independently."""

    user_id: str = Field(..., min_length=1, max_length=128)
    instruction: str = Field(..., min_length=1, max_length=16000)
    context: dict[str, Any] = Field(default_factory=dict)
    reference_date: str | None = None
    max_iterations: int = Field(default=6, ge=1, le=20)
    reasoning_effort: ReasoningEffort = "auto"


class AgentDescriptor(BaseModel):
    """Metadata describing a registered specialist agent."""

    name: str
    purpose: str
    tool_names: list[str]


class TaskRecord(BaseModel):
    """Structured task persisted by ActionAgent tools."""

    task_id: str = Field(default_factory=lambda: f"task_{uuid4().hex[:10]}")
    user_id: str
    title: str
    priority: Literal["low", "medium", "high"] = "medium"
    status: Literal["pending", "in_progress", "completed", "cancelled"] = "pending"
    due_date: str | None = None
    actions: list[str] = Field(default_factory=list)
    requires_approval: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EmailDraftRecord(BaseModel):
    """Approval-gated email draft created by ActionAgent."""

    draft_id: str = Field(default_factory=lambda: f"draft_{uuid4().hex[:10]}")
    user_id: str
    recipient: str
    subject: str
    body: str
    task_id: str | None = None
    status: Literal["awaiting_approval", "approved", "rejected", "sent"] = "awaiting_approval"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ApprovalRecord(BaseModel):
    """Pending external-action approval item."""

    approval_id: str = Field(default_factory=lambda: f"appr_{uuid4().hex[:10]}")
    user_id: str
    action_type: str
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)
    status: Literal["pending", "approved", "rejected"] = "pending"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
