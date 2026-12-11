"""Thread-safe user-isolated store for generated articles and research/workflow reports."""

from datetime import UTC, datetime
from threading import RLock
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from backend.schemas.content import ArticleWorkflowResponse
from backend.schemas.workflow import WorkflowRunResponse


class SavedWorkflowRecord(BaseModel):
    """Persisted UI-friendly summary of a multi-agent workflow or research run."""

    record_id: str = Field(default_factory=lambda: f"wf_{uuid4().hex[:10]}")
    user_id: str
    session_id: str
    status: str
    intent: str | None = None
    final_response: str
    sources: list[str] = Field(default_factory=list)
    agent_results: list[dict[str, Any]] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    pending_approval: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SavedArticleRecord(BaseModel):
    """Persisted UI-friendly record of an Article Writing & Revision run."""

    article_id: str = Field(default_factory=lambda: f"art_{uuid4().hex[:10]}")
    user_id: str
    response: ArticleWorkflowResponse
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WorkspaceArtifactStore:
    """In-memory, user-partitioned history for workflow/research reports and articles."""

    def __init__(self, max_per_user: int = 50) -> None:
        self._lock = RLock()
        self._max_per_user = max_per_user
        self._workflows: dict[str, list[SavedWorkflowRecord]] = {}
        self._articles: dict[str, list[SavedArticleRecord]] = {}

    def record_workflow(self, resp: WorkflowRunResponse) -> SavedWorkflowRecord:
        intent_val = (
            resp.classification.intent if resp.classification is not None else None
        )
        entry = SavedWorkflowRecord(
            user_id=resp.user_id,
            session_id=resp.session_id,
            status=resp.status,
            intent=intent_val,
            final_response=resp.final_response,
            sources=list(resp.sources),
            agent_results=[r.model_dump(mode="json") for r in resp.agent_results],
            trace=list(resp.trace),
            pending_approval=resp.pending_approval,
        )
        with self._lock:
            bucket = self._workflows.setdefault(resp.user_id, [])
            bucket.insert(0, entry)
            del bucket[self._max_per_user :]
        return entry

    def list_workflows(
        self, user_id: str, *, limit: int = 20
    ) -> list[SavedWorkflowRecord]:
        with self._lock:
            return list(self._workflows.get(user_id, []))[:limit]

    def record_article(
        self, user_id: str, resp: ArticleWorkflowResponse
    ) -> SavedArticleRecord:
        entry = SavedArticleRecord(user_id=user_id, response=resp)
        with self._lock:
            bucket = self._articles.setdefault(user_id, [])
            bucket.insert(0, entry)
            del bucket[self._max_per_user :]
        return entry

    def list_articles(
        self, user_id: str, *, limit: int = 20
    ) -> list[SavedArticleRecord]:
        with self._lock:
            return list(self._articles.get(user_id, []))[:limit]
