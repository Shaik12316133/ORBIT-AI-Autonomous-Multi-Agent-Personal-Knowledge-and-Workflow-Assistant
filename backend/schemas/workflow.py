"""Pydantic schemas for the Phase 6 LangGraph Supervisor & Multi-Agent Workflow."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.memory.state_memory import UserMemoryProfile
from backend.schemas.agents import AgentResult, ReasoningEffort
from backend.schemas.planning import AgentName, IntentResult, SentimentResult, TaskPlan


class AgentDelegation(BaseModel):
    """Single agent task delegation issued by the Supervisor."""

    agent_name: AgentName
    subtask_instruction: str = Field(..., min_length=1)


class SupervisorDecision(BaseModel):
    """Dynamic routing decision emitted by SupervisorAgent."""

    action: Literal[
        "delegate",
        "request_approval",
        "validate_and_finish",
        "recover_from_error",
    ]
    delegations: list[AgentDelegation] = Field(default_factory=list)
    reasoning: str = Field(..., min_length=1)


class WorkflowRunRequest(BaseModel):
    """Input request to execute the full multi-agent Supervisor workflow."""

    user_id: str = Field(..., min_length=1, max_length=128)
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=16000)
    reference_date: str | None = None
    max_steps: int = Field(default=6, ge=1, le=12)
    reasoning_effort: ReasoningEffort = "auto"


class WorkflowResumeRequest(BaseModel):
    """Human decision payload to resume an approval-interrupted workflow."""

    user_id: str = Field(..., min_length=1, max_length=128)
    session_id: str = Field(..., min_length=1, max_length=128)
    approved: bool
    note: str | None = Field(default=None, max_length=1000)


class WorkflowRunResponse(BaseModel):
    """Structured outcome from executing or resuming the multi-agent workflow."""

    user_id: str
    session_id: str
    thread_id: str
    status: Literal["completed", "awaiting_approval", "failed"]
    sentiment: SentimentResult | None = None
    classification: IntentResult | None = None
    task_plan: TaskPlan | None = None
    agent_results: list[AgentResult] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    pending_approval: dict[str, Any] | None = None
    approval_resolution: dict[str, Any] | None = None
    validation_summary: str = ""
    final_response: str = ""
    sources: list[str] = Field(default_factory=list)
    step_count: int = 0
    memory_snapshot: UserMemoryProfile | None = None
    reasoning_effort: str = "auto"
    selected_model: str | None = None


class WorkflowStateResponse(BaseModel):
    """Checkpoint state inspection response for a multi-agent workflow thread."""

    user_id: str
    session_id: str
    thread_id: str
    is_interrupted: bool = False
    pending_interrupt: dict[str, Any] | None = None
    message_count: int = 0
    step_count: int = 0
    trace: list[str] = Field(default_factory=list)
    agent_results_count: int = 0
    last_final_response: str | None = None
