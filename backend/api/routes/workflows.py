"""FastAPI routes for Phase 6 Multi-Agent & Phase 9 Article Workflows plus Workspace History."""

from fastapi import APIRouter, Depends, Query

from backend.api.dependencies import (
    get_article_workflow,
    get_multi_agent_workflow,
    get_workspace_store,
)
from backend.graphs.content_graph import ArticleWritingWorkflow
from backend.graphs.main_graph import OrbitMultiAgentWorkflow
from backend.schemas.content import ArticleWorkflowRequest, ArticleWorkflowResponse
from backend.schemas.workflow import (
    WorkflowResumeRequest,
    WorkflowRunRequest,
    WorkflowRunResponse,
    WorkflowStateResponse,
)
from backend.services.workspace_store import (
    SavedArticleRecord,
    SavedWorkflowRecord,
    WorkspaceArtifactStore,
)

router = APIRouter(prefix="/api/v1/workflows", tags=["Multi-Agent Workflows"])


@router.post("/article", response_model=ArticleWorkflowResponse)
def run_article_writing_workflow(
    request: ArticleWorkflowRequest,
    workflow: ArticleWritingWorkflow = Depends(get_article_workflow),
    artifacts: WorkspaceArtifactStore = Depends(get_workspace_store),
) -> ArticleWorkflowResponse:
    """Execute the Phase 9 Research -> Writer -> Reviewer -> Revision workflow."""
    res = workflow.run(request)
    artifacts.record_article(request.user_id, res)
    return res


@router.get("/articles", response_model=list[SavedArticleRecord])
def list_generated_articles(
    user_id: str = Query(..., min_length=1, max_length=128),
    limit: int = Query(default=20, ge=1, le=50),
    artifacts: WorkspaceArtifactStore = Depends(get_workspace_store),
) -> list[SavedArticleRecord]:
    """List recently generated and reviewed articles for user_id."""
    return artifacts.list_articles(user_id, limit=limit)


@router.post("/run", response_model=WorkflowRunResponse)
def run_multi_agent_workflow(
    request: WorkflowRunRequest,
    workflow: OrbitMultiAgentWorkflow = Depends(get_multi_agent_workflow),
    artifacts: WorkspaceArtifactStore = Depends(get_workspace_store),
) -> WorkflowRunResponse:
    """Execute the full supervised LangGraph multi-agent workflow."""
    res = workflow.run(request)
    artifacts.record_workflow(res)
    return res


@router.post("/resume", response_model=WorkflowRunResponse)
def resume_multi_agent_workflow(
    request: WorkflowResumeRequest,
    workflow: OrbitMultiAgentWorkflow = Depends(get_multi_agent_workflow),
    artifacts: WorkspaceArtifactStore = Depends(get_workspace_store),
) -> WorkflowRunResponse:
    """Resume a workflow thread paused at a human approval checkpoint."""
    res = workflow.resume(request)
    artifacts.record_workflow(res)
    return res


@router.get("/history", response_model=list[SavedWorkflowRecord])
def list_workflow_history(
    user_id: str = Query(..., min_length=1, max_length=128),
    limit: int = Query(default=20, ge=1, le=50),
    artifacts: WorkspaceArtifactStore = Depends(get_workspace_store),
) -> list[SavedWorkflowRecord]:
    """List recent multi-agent runs and research reports for user_id."""
    return artifacts.list_workflows(user_id, limit=limit)


@router.get("/{session_id}/state", response_model=WorkflowStateResponse)
def get_workflow_state(
    session_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    workflow: OrbitMultiAgentWorkflow = Depends(get_multi_agent_workflow),
) -> WorkflowStateResponse:
    """Inspect persisted LangGraph workflow checkpoint and pending interrupts."""
    return workflow.get_state(user_id, session_id)
