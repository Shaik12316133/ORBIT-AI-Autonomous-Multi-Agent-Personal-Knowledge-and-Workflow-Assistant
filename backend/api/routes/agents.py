"""API routes for inspecting and invoking Phase 5 specialist tool-using agents."""

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from backend.api.dependencies import get_action_store, get_specialist_agents
from backend.agents.base import BaseSpecialistAgent
from backend.schemas.agents import (
    AgentDescriptor,
    AgentResult,
    AgentRunRequest,
    ApprovalRecord,
    TaskRecord,
)
from backend.tools.action_tools import ActionStore

router = APIRouter(prefix="/api/v1/agents", tags=["Specialist Agents"])


class CreateTaskAPIRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=240)
    priority: Literal["low", "medium", "high"] = "medium"
    due_date: str | None = None
    actions: list[str] = Field(default_factory=list)
    requires_approval: bool = False


class UpdateTaskStatusAPIRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    status: Literal["pending", "in_progress", "completed", "cancelled"]


class ResolveApprovalAPIRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    approved: bool


@router.get("", response_model=list[AgentDescriptor])
def list_specialist_agents(
    agents: dict[str, BaseSpecialistAgent] = Depends(get_specialist_agents),
) -> list[AgentDescriptor]:
    """List available specialist agents and their registered tool names."""
    return [agent.describe() for agent in agents.values()]


@router.post("/{agent_name}/run", response_model=AgentResult)
def run_specialist_agent(
    agent_name: str,
    request: AgentRunRequest,
    agents: dict[str, BaseSpecialistAgent] = Depends(get_specialist_agents),
) -> AgentResult:
    """Invoke a specialist tool-using agent directly and return AgentResult."""
    agent = agents.get(agent_name.strip().lower())
    if agent is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown specialist agent '{agent_name}'. Available: {sorted(agents.keys())}",
        )
    return agent.run(request)


@router.get("/actions/state")
def get_user_action_state(
    user_id: str = Query(..., min_length=1, max_length=128),
    action_store: ActionStore = Depends(get_action_store),
) -> dict[str, Any]:
    """Inspect tasks, email drafts, and pending approvals for user_id."""
    return {
        "user_id": user_id,
        "tasks": [t.model_dump(mode="json") for t in action_store.list_tasks(user_id)],
        "email_drafts": [
            d.model_dump(mode="json") for d in action_store.list_email_drafts(user_id)
        ],
        "approvals": [
            a.model_dump(mode="json") for a in action_store.list_approvals(user_id)
        ],
    }


@router.post("/actions/tasks", response_model=TaskRecord, status_code=201)
def create_user_task(
    request: CreateTaskAPIRequest,
    action_store: ActionStore = Depends(get_action_store),
) -> TaskRecord:
    """Create a structured task directly via the Task Dashboard API."""
    record = TaskRecord(
        user_id=request.user_id,
        title=request.title,
        priority=request.priority,
        due_date=request.due_date,
        actions=list(request.actions),
        requires_approval=request.requires_approval,
    )
    return action_store.add_task(record)


@router.patch("/actions/tasks/{task_id}", response_model=TaskRecord)
def update_user_task_status(
    task_id: str,
    request: UpdateTaskStatusAPIRequest,
    action_store: ActionStore = Depends(get_action_store),
) -> TaskRecord:
    """Update status for a user-owned task."""
    try:
        return action_store.update_task_status(request.user_id, task_id, request.status)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/actions/approvals/{approval_id}/resolve", response_model=ApprovalRecord)
def resolve_user_approval(
    approval_id: str,
    request: ResolveApprovalAPIRequest,
    action_store: ActionStore = Depends(get_action_store),
) -> ApprovalRecord:
    """Approve or reject a pending external action or email draft."""
    try:
        return action_store.resolve_approval(
            request.user_id, approval_id, approved=request.approved
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
