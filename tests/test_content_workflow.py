"""Tests for Phase 9 autonomous Article Writing & Revision LangGraph workflow."""

from typing import Any

from fastapi.testclient import TestClient

from backend.agents.content_agent import ContentAgent
from backend.core.config import get_settings
from backend.graphs.content_graph import ArticleWritingWorkflow, ContentState
from backend.main import create_app
from backend.prompts.templates import PromptRegistry
from backend.schemas.content import ArticleWorkflowRequest, ArticleWorkflowResponse


def test_article_prompt_templates_registered_and_valid() -> None:
    registry = PromptRegistry()
    names = set(registry.list_text_templates())
    assert {"article_writer", "article_reviewer", "article_revision"}.issubset(names)

    writer_prompt = registry.format_text(
        "article_writer",
        topic="RAG Architecture",
        target_audience="AI Engineers",
        min_words=200,
        instructions="Cover indexing and retrieval.",
        research_context="[1] https://example.com/rag",
    )
    assert "RAG Architecture" in writer_prompt
    assert "https://example.com/rag" in writer_prompt

    reviewer_prompt = registry.format_text(
        "article_reviewer",
        topic="RAG Architecture",
        target_audience="AI Engineers",
        min_words=200,
        approval_threshold=8,
        structural_report="{'meets_structure_bar': True}",
        sources="https://example.com/rag",
        draft="# RAG\nSample content.",
    )
    assert "Approval Score Threshold: 8/10" in reviewer_prompt

    revision_prompt = registry.format_text(
        "article_revision",
        topic="RAG Architecture",
        target_audience="AI Engineers",
        min_words=200,
        score=6,
        feedback="Add citations.",
        missing_information="Hybrid retrieval details",
        research_context="[1] https://example.com/rag",
        previous_draft="# RAG\nShort draft.",
    )
    assert "Previous Review Score: 6/10" in revision_prompt


def test_content_workflow_conditional_routing_and_max_revisions() -> None:
    """Verify reviewer -> revision -> reviewer loop and max_revisions termination."""
    state_needs_revision: ContentState = {
        "user_id": "u1",
        "topic": "Vector Databases",
        "instructions": "",
        "target_audience": "engineers",
        "min_words": 100,
        "approval_threshold": 8,
        "max_revisions": 2,
        "include_web_research": False,
        "research_findings": [],
        "sources": [],
        "draft": "# Draft",
        "final_article": "",
        "score": 6,
        "approved": False,
        "feedback": "Needs deeper comparison.",
        "missing_information": ["Benchmark metrics"],
        "revision_count": 0,
        "revision_history": [],
        "trace": [],
        "model_used": "",
        "fallback_used": False,
    }
    assert ArticleWritingWorkflow._route_after_review(state_needs_revision) == "revision_node"

    state_maxed = {**state_needs_revision, "revision_count": 2, "approved": False}
    assert ArticleWritingWorkflow._route_after_review(state_maxed) == "finalize"

    state_approved = {**state_needs_revision, "revision_count": 1, "score": 9, "approved": True}
    assert ArticleWritingWorkflow._route_after_review(state_approved) == "finalize"

    # Controlled multi-node loop verification using deterministic node overrides on subclass
    class _ControlledLoopWorkflow(ArticleWritingWorkflow):
        def _research_node(self, state: ContentState) -> dict[str, Any]:
            return {
                "research_findings": ["[Source 1] LangGraph supports cyclic graphs."],
                "sources": ["https://langchain-ai.github.io/langgraph/"],
                "trace": [*state.get("trace", []), "research_node(sources=1)"],
            }

        def _writer_node(self, state: ContentState) -> dict[str, Any]:
            return {
                "draft": "# Initial Draft\nLangGraph builds cyclic graphs.",
                "trace": [*state.get("trace", []), "writer_node"],
            }

        def _reviewer_node(self, state: ContentState) -> dict[str, Any]:
            rev = int(state.get("revision_count", 0))
            approved = rev >= 1
            score = 9 if approved else 6
            entry = {
                "iteration": rev,
                "stage": "initial_draft" if rev == 0 else "revision",
                "score": score,
                "approved": approved,
                "feedback": "Approved with citations." if approved else "Expand draft & add citations.",
                "missing_information": [] if approved else ["Citations missing"],
                "word_count": 40,
                "heading_count": 1,
                "has_citations": approved,
                "model_used": "deterministic-check",
            }
            return {
                "score": score,
                "approved": approved,
                "feedback": entry["feedback"],
                "missing_information": entry["missing_information"],
                "revision_history": [*state.get("revision_history", []), entry],
                "trace": [*state.get("trace", []), f"reviewer_node(score={score}, approved={approved})"],
            }

        def _revision_node(self, state: ContentState) -> dict[str, Any]:
            next_rev = int(state.get("revision_count", 0)) + 1
            return {
                "draft": (
                    "# LangGraph State Machines\n\n"
                    "LangGraph orchestrates cycles using conditional edges [1].\n\n"
                    "## References\n[1] https://langchain-ai.github.io/langgraph/"
                ),
                "revision_count": next_rev,
                "trace": [*state.get("trace", []), f"revision_node({next_rev})"],
            }

    wf = _ControlledLoopWorkflow(settings=get_settings())
    out = wf.run(
        ArticleWorkflowRequest(
            user_id="loop_tester",
            topic="LangGraph Conditional Loops",
            min_words=80,
            max_revisions=2,
            include_web_research=False,
        )
    )
    assert out.status == "approved"
    assert out.approved is True
    assert out.revision_count == 1
    assert len(out.revision_history) == 2
    assert out.revision_history[0].stage == "initial_draft"
    assert out.revision_history[1].stage == "revision"
    assert out.sources == ["https://langchain-ai.github.io/langgraph/"]
    assert "https://langchain-ai.github.io/langgraph/" in out.final_article
    assert out.trace == [
        "research_node(sources=1)",
        "writer_node",
        "reviewer_node(score=6, approved=False)",
        "revision_node(1)",
        "reviewer_node(score=9, approved=True)",
        "finalize",
    ]


def test_live_article_workflow_via_content_agent_and_api() -> None:
    """End-to-end live test with Tavily research, Groq writer/reviewer/revision, and FastAPI."""
    agent = ContentAgent(settings=get_settings())
    req = ArticleWorkflowRequest(
        user_id="phase9_live_user",
        topic="Advantages of Hybrid RAG with Vector Search and Reranking",
        instructions="Keep concise, technical, and include References with retrieved URLs.",
        min_words=160,
        approval_threshold=8,
        max_revisions=1,
        include_web_research=True,
    )
    res = agent.run_article_workflow(req)
    assert isinstance(res, ArticleWorkflowResponse)
    assert res.status in {"approved", "max_revisions_reached"}
    assert len(res.final_article) > 200
    assert 1 <= res.score <= 10
    assert len(res.revision_history) >= 1
    assert len(res.sources) >= 1
    assert res.trace[0].startswith("research_node(")
    assert res.trace[-1] == "finalize"

    # Verify FastAPI endpoint & middleware telemetry
    client = TestClient(create_app())
    api_resp = client.post(
        "/api/v1/workflows/article",
        json={
            "user_id": "phase9_api_user",
            "topic": "Benefits of Pydantic Structured Outputs in LLM Pipelines",
            "min_words": 150,
            "approval_threshold": 7,
            "max_revisions": 1,
            "include_web_research": False,
            "provided_notes": [
                "Pydantic v2 validates JSON schemas emitted by language models and prevents runtime type errors."
            ],
            "provided_sources": ["https://docs.pydantic.dev/latest/"],
        },
    )
    assert api_resp.status_code == 200
    body = api_resp.json()
    assert body["status"] in {"approved", "max_revisions_reached"}
    assert "https://docs.pydantic.dev/latest/" in body["sources"]
    assert len(body["revision_history"]) >= 1

    metrics_resp = client.get("/api/v1/metrics/executions?agent_name=content_workflow")
    assert metrics_resp.status_code == 200
    assert any(m["user_id"] == "phase9_api_user" for m in metrics_resp.json())
