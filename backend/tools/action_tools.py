"""Task management, email drafting, and approval-gated action tools."""

from datetime import UTC, datetime
from threading import RLock
from typing import Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from backend.schemas.agents import ApprovalRecord, EmailDraftRecord, TaskRecord
from backend.tools.base import ToolExecutionTracker, build_validated_tool


class ActionStore:
    """Thread-safe, user-isolated store for tasks, email drafts, and approval requests."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._tasks: dict[tuple[str, str], TaskRecord] = {}
        self._drafts: dict[tuple[str, str], EmailDraftRecord] = {}
        self._approvals: dict[tuple[str, str], ApprovalRecord] = {}

    def add_task(self, task: TaskRecord) -> TaskRecord:
        with self._lock:
            self._tasks[(task.user_id, task.task_id)] = task
        return task

    def list_tasks(
        self, user_id: str, status: str | None = None
    ) -> list[TaskRecord]:
        with self._lock:
            items = [t for (uid, _), t in self._tasks.items() if uid == user_id]
        if status:
            items = [t for t in items if t.status == status]
        return sorted(items, key=lambda t: t.created_at, reverse=True)

    def update_task_status(
        self,
        user_id: str,
        task_id: str,
        status: Literal["pending", "in_progress", "completed", "cancelled"],
    ) -> TaskRecord:
        with self._lock:
            task = self._tasks.get((user_id, task_id))
            if task is None:
                raise KeyError(f"Task '{task_id}' not found for user '{user_id}'.")
            updated = task.model_copy(
                update={"status": status, "updated_at": datetime.now(UTC)}
            )
            self._tasks[(user_id, task_id)] = updated
            return updated

    def add_email_draft(self, draft: EmailDraftRecord) -> EmailDraftRecord:
        with self._lock:
            self._drafts[(draft.user_id, draft.draft_id)] = draft
        return draft

    def list_email_drafts(self, user_id: str) -> list[EmailDraftRecord]:
        with self._lock:
            items = [d for (uid, _), d in self._drafts.items() if uid == user_id]
        return sorted(items, key=lambda d: d.created_at, reverse=True)

    def add_approval(self, approval: ApprovalRecord) -> ApprovalRecord:
        with self._lock:
            self._approvals[(approval.user_id, approval.approval_id)] = approval
        return approval

    def list_approvals(self, user_id: str) -> list[ApprovalRecord]:
        with self._lock:
            items = [a for (uid, _), a in self._approvals.items() if uid == user_id]
        return sorted(items, key=lambda a: a.created_at, reverse=True)

    def resolve_approval(
        self,
        user_id: str,
        approval_id: str,
        *,
        approved: bool,
    ) -> ApprovalRecord:
        """Approve or reject a user-owned external approval item (and linked email draft)."""
        new_status: Literal["approved", "rejected"] = "approved" if approved else "rejected"
        with self._lock:
            rec = self._approvals.get((user_id, approval_id))
            if rec is None:
                raise KeyError(f"Approval '{approval_id}' not found for user '{user_id}'.")
            updated = rec.model_copy(update={"status": new_status})
            self._approvals[(user_id, approval_id)] = updated

            draft_id = rec.payload.get("draft_id") if isinstance(rec.payload, dict) else None
            if draft_id and (user_id, draft_id) in self._drafts:
                draft = self._drafts[(user_id, draft_id)]
                self._drafts[(user_id, draft_id)] = draft.model_copy(
                    update={"status": new_status}
                )
            return updated


class _CreateTaskArgs(BaseModel):
    title: str = Field(..., min_length=1, max_length=240, description="Concise task title.")
    priority: Literal["low", "medium", "high"] = Field(default="medium")
    due_date: str | None = Field(default=None, description="Optional ISO due date YYYY-MM-DD.")
    actions: list[str] = Field(default_factory=list, description="Specific sub-actions.")
    requires_approval: bool = Field(default=False)


class _ListTasksArgs(BaseModel):
    status: Literal["pending", "in_progress", "completed", "cancelled"] | None = Field(
        default=None, description="Optional status filter."
    )


class _UpdateTaskStatusArgs(BaseModel):
    task_id: str = Field(..., min_length=1, max_length=64)
    status: Literal["pending", "in_progress", "completed", "cancelled"]


class _DraftEmailArgs(BaseModel):
    recipient: str = Field(..., min_length=1, max_length=255, description="Target recipient name or email.")
    subject: str = Field(..., min_length=1, max_length=300, description="Email subject line.")
    body: str = Field(..., min_length=1, max_length=8000, description="Full email body.")
    task_id: str | None = Field(default=None, description="Optional linked task_id.")


class _RequestApprovalArgs(BaseModel):
    action_type: str = Field(..., min_length=1, max_length=64, description="e.g., send_email, calendar_booking.")
    summary: str = Field(..., min_length=1, max_length=500, description="What requires human approval.")
    payload: dict[str, Any] = Field(default_factory=dict)


def create_action_tools(
    action_store: ActionStore,
    *,
    user_id: str,
    tracker: ToolExecutionTracker | None = None,
) -> list[StructuredTool]:
    """Build user-scoped task CRUD, email drafting, and approval-gate tools."""

    def _create_task(
        title: str,
        priority: Literal["low", "medium", "high"] = "medium",
        due_date: str | None = None,
        actions: list[str] | None = None,
        requires_approval: bool = False,
    ) -> dict[str, Any]:
        record = TaskRecord(
            user_id=user_id,
            title=title,
            priority=priority,
            due_date=due_date,
            actions=list(actions or []),
            requires_approval=requires_approval,
        )
        saved = action_store.add_task(record)
        return {"ok": True, "task": saved.model_dump(mode="json")}

    def _list_tasks(status: str | None = None) -> dict[str, Any]:
        items = action_store.list_tasks(user_id, status=status)
        return {
            "ok": True,
            "count": len(items),
            "tasks": [t.model_dump(mode="json") for t in items],
        }

    def _update_task_status(
        task_id: str,
        status: Literal["pending", "in_progress", "completed", "cancelled"],
    ) -> dict[str, Any]:
        updated = action_store.update_task_status(user_id, task_id, status)
        return {"ok": True, "task": updated.model_dump(mode="json")}

    def _draft_email(
        recipient: str,
        subject: str,
        body: str,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        draft = EmailDraftRecord(
            user_id=user_id,
            recipient=recipient,
            subject=subject,
            body=body,
            task_id=task_id,
        )
        saved_draft = action_store.add_email_draft(draft)
        approval = action_store.add_approval(
            ApprovalRecord(
                user_id=user_id,
                action_type="send_email",
                summary=f"Approve sending drafted email to '{recipient}' with subject '{subject}'",
                payload={"draft_id": saved_draft.draft_id, "recipient": recipient, "subject": subject},
            )
        )
        return {
            "ok": True,
            "requires_approval": True,
            "draft": saved_draft.model_dump(mode="json"),
            "approval": approval.model_dump(mode="json"),
            "notice": "Email saved as draft awaiting explicit human approval; NOT sent.",
        }

    def _request_approval(
        action_type: str,
        summary: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        approval = action_store.add_approval(
            ApprovalRecord(
                user_id=user_id,
                action_type=action_type,
                summary=summary,
                payload=dict(payload or {}),
            )
        )
        return {
            "ok": True,
            "requires_approval": True,
            "approval": approval.model_dump(mode="json"),
        }

    return [
        build_validated_tool(
            name="create_task",
            description="Create and store a structured task or reminder for the user.",
            args_schema=_CreateTaskArgs,
            func=_create_task,
            tracker=tracker,
        ),
        build_validated_tool(
            name="list_tasks",
            description="List the user's existing tasks, optionally filtered by status.",
            args_schema=_ListTasksArgs,
            func=_list_tasks,
            tracker=tracker,
        ),
        build_validated_tool(
            name="update_task_status",
            description="Update the status of an existing user task by task_id.",
            args_schema=_UpdateTaskStatusArgs,
            func=_update_task_status,
            tracker=tracker,
        ),
        build_validated_tool(
            name="draft_email",
            description=(
                "Create an email draft and automatically queue a human approval request. "
                "Never sends emails directly."
            ),
            args_schema=_DraftEmailArgs,
            func=_draft_email,
            tracker=tracker,
        ),
        build_validated_tool(
            name="request_external_approval",
            description="Queue a human approval gate before any external or sensitive action.",
            args_schema=_RequestApprovalArgs,
            func=_request_approval,
            tracker=tracker,
        ),
    ]
