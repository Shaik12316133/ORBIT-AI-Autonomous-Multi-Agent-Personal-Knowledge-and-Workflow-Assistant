"""Pydantic schemas for the unified LangGraph MVP orchestrator and agent pipelines."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.memory.state_memory import UserMemoryProfile
from backend.schemas.planning import IntentResult, SentimentResult, TaskPlan


class PipelineStepResult(BaseModel):
    """Structured JSON contract returned by each specialized MVP pipeline."""

    pipeline_name: str
    status: Literal["completed", "awaiting_approval", "needs_clarification", "failed"]
    summary: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    model_used: str
    fallback_used: bool = False


class OrbitRunRequest(BaseModel):
    """Unified request to execute the ORBIT MVP orchestrator workflow."""

    user_id: str = Field(..., min_length=1, max_length=128)
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=16000)
    reference_date: str | None = Field(
        default=None,
        description="Optional ISO date (YYYY-MM-DD) for relative date resolution.",
    )


class OrbitRunResponse(BaseModel):
    """End-to-end structured outcome from the ORBIT MVP orchestrator."""

    user_id: str
    session_id: str
    thread_id: str
    active_route: str
    pipeline_trace: list[str]
    sentiment: SentimentResult
    classification: IntentResult
    task_plan: TaskPlan
    pipeline_outputs: list[PipelineStepResult]
    requires_approval: bool
    final_response: str
    model_used: str
    fallback_used: bool
    memory_snapshot: UserMemoryProfile


class OrbitThreadStateResponse(BaseModel):
    """Inspection view of persisted LangGraph checkpoint state for a thread."""

    user_id: str
    session_id: str
    thread_id: str
    message_count: int
    active_route: str | None = None
    pipeline_trace: list[str] = Field(default_factory=list)
    last_task_plan: dict[str, Any] | None = None
    last_final_response: str | None = None
