"""Live integration tests for Phase 5 specialist tool-using agents and endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.agents.action_agent import ActionAgent
from backend.agents.content_agent import ContentAgent
from backend.agents.knowledge_agent import KnowledgeAgent
from backend.agents.research_agent import ResearchAgent
from backend.core.config import get_settings
from backend.main import create_app
from backend.rag.embeddings import EmbeddingService
from backend.rag.retrieval import RAGService
from backend.rag.vectorstore import KnowledgeVectorStore
from backend.schemas.agents import AgentResult, AgentRunRequest
from backend.schemas.rag import IngestTextRequest
from backend.tools.action_tools import ActionStore


def test_knowledge_agent_uses_rag_tools_and_cites(tmp_path: Path) -> None:
    settings = get_settings()
    emb = EmbeddingService(settings)
    store = KnowledgeVectorStore(
        persist_directory=tmp_path / "ka_chroma",
        collection_name="ka_test",
        embedding_service=emb,
        settings=settings,
    )
    rag = RAGService(settings=settings, embedding_service=emb, vectorstore=store)
    rag.ingest_text(
        IngestTextRequest(
            user_id="agent_user",
            filename="orbit_policy.md",
            content="ORBIT Policy POL-7: All production deployments must pass the pytest evaluation suite.",
        )
    )

    agent = KnowledgeAgent(rag_service=rag, settings=settings)
    res = agent.run(
        AgentRunRequest(
            user_id="agent_user",
            instruction="What does ORBIT Policy POL-7 require according to my uploaded documents?",
        )
    )
    assert isinstance(res, AgentResult)
    assert res.agent_name == "knowledge_agent"
    assert res.status == "completed"
    assert len(res.tool_executions) >= 1
    assert any(
        t.tool_name in {"query_knowledge_base", "search_user_documents"}
        for t in res.tool_executions
    )
    assert "pytest" in res.summary.lower() or any("pytest" in f.lower() for f in res.findings)


def test_research_agent_live_tavily_search() -> None:
    agent = ResearchAgent(settings=get_settings())
    res = agent.run(
        AgentRunRequest(
            user_id="agent_user",
            instruction="Search the web for LangGraph Python library official documentation and summarize what it is used for.",
        )
    )
    assert res.agent_name == "research_agent"
    assert res.status == "completed"
    assert any(t.tool_name == "tavily_web_search" and t.status == "success" for t in res.tool_executions)
    assert len(res.sources) >= 1


def test_action_agent_creates_task_draft_and_requires_approval() -> None:
    store = ActionStore()
    agent = ActionAgent(action_store=store, settings=get_settings())
    res = agent.run(
        AgentRunRequest(
            user_id="action_user",
            instruction=(
                "Create a medium priority task to follow up with Grand Hotel tomorrow, "
                "and draft an email to reservations@grandhotel.example asking for a revised quotation."
            ),
            reference_date="2026-12-10",
        )
    )
    assert res.agent_name == "action_agent"
    assert res.requires_approval is True
    assert res.status == "awaiting_approval"
    assert any(t.tool_name == "create_task" for t in res.tool_executions)
    assert any(t.tool_name == "draft_email" for t in res.tool_executions)
    assert len(store.list_tasks("action_user")) >= 1
    assert len(store.list_email_drafts("action_user")) >= 1
    assert len(store.list_approvals("action_user")) >= 1


def test_content_agent_writes_and_checks_draft_quality() -> None:
    agent = ContentAgent(settings=get_settings())
    res = agent.run(
        AgentRunRequest(
            user_id="content_user",
            instruction="Write a structured markdown article (~150 words) explaining why RAG improves LLM grounding, and verify its quality.",
        )
    )
    assert res.agent_name == "content_agent"
    assert res.status == "completed"
    assert any(t.tool_name == "analyze_content_quality" for t in res.tool_executions)


def test_agents_api_list_run_and_action_state() -> None:
    client = TestClient(create_app())

    list_resp = client.get("/api/v1/agents")
    assert list_resp.status_code == 200
    names = {item["name"] for item in list_resp.json()}
    assert names == {"knowledge_agent", "research_agent", "action_agent", "content_agent"}

    missing_resp = client.post(
        "/api/v1/agents/nonexistent/run",
        json={"user_id": "u1", "instruction": "Hi"},
    )
    assert missing_resp.status_code == 404

    run_resp = client.post(
        "/api/v1/agents/action_agent/run",
        json={
            "user_id": "api_action_user",
            "instruction": "Create a task to review ORBIT Phase 5 code tomorrow.",
            "reference_date": "2026-12-10",
        },
    )
    assert run_resp.status_code == 200
    assert run_resp.json()["agent_name"] == "action_agent"

    state_resp = client.get(
        "/api/v1/agents/actions/state",
        params={"user_id": "api_action_user"},
    )
    assert state_resp.status_code == 200
    assert len(state_resp.json()["tasks"]) >= 1
