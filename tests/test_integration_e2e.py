"""Phase 12 End-to-End Integration Suite covering all 18 production verification scenarios."""

import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ValidationError

from backend.agents.research_agent import ResearchAgent
from backend.core.config import Settings, get_settings
from backend.core.exceptions import (
    ExecutionTimeoutError,
    ProviderNotConfiguredError,
    UnsupportedProviderError,
)
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.graphs.main_graph import OrbitMultiAgentWorkflow
from backend.main import create_app
from backend.memory.state_memory import UniversalStateMemory
from backend.middleware.pipeline import MiddlewarePipeline
from backend.schemas.agents import AgentResult, AgentRunRequest
from backend.schemas.chat import ChatMessageItem, ChatRequest
from backend.schemas.conversation import ConversationTurnRequest, CreateSessionRequest
from backend.schemas.mcp import MCPCallRequest
from backend.schemas.memory import CreateMemoryRequest
from backend.schemas.middleware import MiddlewareConfig
from backend.schemas.workflow import WorkflowResumeRequest, WorkflowRunRequest
from backend.services.chat_service import ChatService
from backend.services.conversation_manager import ConversationManager
from backend.services.mcp_client import ORBITMCPClient


def test_scenarios_01_02_03_conversation_multiturn_and_summarization() -> None:
    """Scenarios 1-3: Simple conversation, multi-turn recall, and long-history summarization."""
    settings = get_settings()
    llm_factory = LLMFactory(settings)

    # 1. Simple conversational request
    chat = ChatService(llm_factory=llm_factory, settings=settings)
    simple = chat.complete(
        ChatRequest(
            message="Reply with one short greeting confirming ORBIT is online.",
            max_tokens=64,
            temperature=0.0,
        )
    )
    assert len(simple.reply.strip()) > 0
    assert simple.usage.total_tokens > 0

    # 2. Multi-turn conversation & 3. Long conversation summarization
    mgr = ConversationManager(llm_factory=llm_factory, settings=settings)
    sess = mgr.create_session(CreateSessionRequest(user_id="e2e_conv_user", title="Phase 12 Chat"))
    mgr.run_turn(sess.session_id, ConversationTurnRequest(user_id="e2e_conv_user", message="Remember project codename FALCON-92."))
    turn2 = mgr.run_turn(sess.session_id, ConversationTurnRequest(user_id="e2e_conv_user", message="What project codename did I just mention?"))
    assert "falcon" in turn2.reply.lower()

    # Add extra turns and compress with real summarization
    mgr.run_turn(sess.session_id, ConversationTurnRequest(user_id="e2e_conv_user", message="Database is PostgreSQL on Windows 11."))
    mgr.run_turn(sess.session_id, ConversationTurnRequest(user_id="e2e_conv_user", message="Frontend is Streamlit talking to FastAPI."))
    summ = mgr.summarize_session("e2e_conv_user", sess.session_id, keep_messages=2)
    assert summ.summarized is True
    assert summ.rolling_summary is not None and len(summ.rolling_summary.strip()) > 10
    assert summ.archived_added >= 1


def test_scenarios_04_05_upload_rag_and_semantic_search() -> None:
    """Scenarios 4-5: Document file upload, hybrid semantic search, and cited RAG Q&A."""
    app = create_app()
    uid = f"e2e_rag_{uuid4().hex[:6]}"
    doc_bytes = (
        b"ORBIT Incident Runbook REV-4\n\n"
        b"Section 2: Whenever ChromaDB ingestion fails checksum validation, operator must run reindex_collection.\n"
        b"Maximum retry delay is 30 seconds before escalating to the on-call engineer."
    )
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/knowledge/ingest/file",
            data={"user_id": uid},
            files={"file": ("runbook_rev4.txt", doc_bytes, "text/plain")},
        )
        assert up.status_code == 201
        doc_id = up.json()["document"]["doc_id"]

        # 5. Semantic search
        hits = client.post(
            "/api/v1/knowledge/search",
            json={"user_id": uid, "query": "What should an operator run if checksum validation fails?", "top_k": 3},
        )
        assert hits.status_code == 200
        assert len(hits.json()) >= 1
        assert any("reindex_collection" in h["content"] for h in hits.json())

        # 4. Grounded RAG retrieval with citations
        qa = client.post(
            "/api/v1/knowledge/query",
            json={"user_id": uid, "query": "According to the runbook, what command should run when checksum validation fails?", "top_k": 3},
        )
        assert qa.status_code == 200
        q_body = qa.json()
        assert q_body["grounded"] is True
        assert len(q_body["citations"]) >= 1
        assert "reindex_collection" in q_body["answer"]

        client.delete(f"/api/v1/knowledge/documents/{doc_id}", params={"user_id": uid})


def test_scenarios_06_07_08_09_research_delegation_reports_and_articles() -> None:
    """Scenarios 6-9: Web research, multi-agent delegation, research reports, and article revision."""
    app = create_app()
    uid = f"e2e_multi_{uuid4().hex[:6]}"

    # 6. Web research agent directly
    researcher = ResearchAgent(
        settings=get_settings(),
        middleware=MiddlewarePipeline(
            config=MiddlewareConfig(execution_timeout_seconds=90.0),
            settings=get_settings(),
        ),
    )
    res_agent = researcher.run(
        AgentRunRequest(
            user_id=uid,
            instruction="Use tavily_web_search once to search ChromaDB vector database capabilities and summarize two features concisely with sources.",
            max_iterations=4,
        )
    )
    assert res_agent.status == "completed"
    assert len(res_agent.sources) >= 1

    # 7 & 8. Multi-agent delegation + saved workflow research report via FastAPI
    with TestClient(app) as client:
        wf_resp = client.post(
            "/api/v1/workflows/run",
            json={
                "user_id": uid,
                "session_id": f"sess_wf_{uuid4().hex[:6]}",
                "message": (
                    "Using research_agent once (tavily_web_search only, do NOT call fetch_webpage_text), "
                    "find what FastAPI lifespan events do and summarize two key takeaways with source URLs."
                ),
            },
        )
        assert wf_resp.status_code == 200
        wf_body = wf_resp.json()
        assert wf_body["status"] == "completed"
        assert len(wf_body["agent_results"]) >= 1

        hist = client.get("/api/v1/workflows/history", params={"user_id": uid})
        assert hist.status_code == 200
        assert len(hist.json()) >= 1

        # 9. Article writing and revision workflow
        art = client.post(
            "/api/v1/workflows/article",
            json={
                "user_id": uid,
                "topic": "Benefits of Hybrid Vector and Lexical Retrieval in RAG",
                "min_words": 150,
                "approval_threshold": 7,
                "max_revisions": 1,
                "include_web_research": False,
                "provided_notes": [
                    "Combining dense MiniLM cosine similarity with BM25 lexical search improves exact code and entity recall."
                ],
                "provided_sources": ["https://docs.trychroma.com/"],
            },
        )
        assert art.status_code == 200
        assert len(art.json()["revision_history"]) >= 1
        assert art.json()["status"] in {"approved", "max_revisions_reached"}


def test_scenarios_10_11_12_13_18_tasks_approvals_switching_postgres_isolation() -> None:
    """Scenarios 10-13 & 18: Task creation, approval gates, thread switching, Postgres persistence, cross-user isolation."""
    settings = get_settings()
    if settings.database_url is None or not settings.database_url.get_secret_value().strip():
        pytest.fail("DATABASE_URL required for PostgreSQL persistence verification.")

    tag = uuid4().hex[:8]
    user_a = f"e2e_user_a_{tag}"
    user_b = f"e2e_user_b_{tag}"
    sess_1 = f"e2e_s1_{tag}"
    sess_2 = f"e2e_s2_{tag}"

    # 10 & 11: Task creation + LangGraph approval checkpoint pause & resume + Postgres persistence (12 & 13)
    mem1 = UniversalStateMemory(settings=settings)
    try:
        wf1 = OrbitMultiAgentWorkflow(settings=settings, state_memory=mem1)
        paused = wf1.run(
            WorkflowRunRequest(
                user_id=user_a,
                session_id=sess_1,
                message=(
                    "Create a task to follow up with Skyline Hotel tomorrow and draft an email "
                    "to bookings@skylinehotel.example requesting a revised quotation."
                ),
                reference_date="2026-12-11",
            )
        )
        assert len(wf1.action_store.list_tasks(user_a)) >= 1
        assert len(wf1.action_store.list_tasks(user_b)) == 0  # 18. cross-user task isolation

        if paused.status == "awaiting_approval":
            resumed = wf1.resume(
                WorkflowResumeRequest(
                    user_id=user_a,
                    session_id=sess_1,
                    approved=True,
                    note="Approved by manager.",
                )
            )
            assert resumed.status == "completed"
            assert resumed.approval_resolution["approved"] is True

        # Switch threads & seed second thread + distinct long-term memories for user_a and user_b
        mem1.threads.upsert_thread(user_id=user_a, session_id=sess_2, title="Second Thread")
        mem1.threads.switch_active_thread(user_a, sess_2)
        mem1.long_term.create_or_upsert(
            CreateMemoryRequest(
                user_id=user_a,
                category="preference",
                content="User A secret code ALPHA-999 and prefers FastAPI.",
                importance=0.9,
            )
        )
        mem1.long_term.create_or_upsert(
            CreateMemoryRequest(
                user_id=user_b,
                category="preference",
                content="User B secret code OMEGA-111.",
                importance=0.9,
            )
        )
    finally:
        if mem1.db_manager is not None:
            mem1.db_manager.close()

    # Re-open a fresh UniversalStateMemory to verify PostgreSQL durability (12, 13, 18)
    mem2 = UniversalStateMemory(settings=settings)
    try:
        threads_a = {t.session_id for t in mem2.threads.list_threads(user_a)}
        assert {sess_1, sess_2}.issubset(threads_a)
        assert all(t.user_id == user_a for t in mem2.threads.list_threads(user_a))
        assert not any(t.session_id in {sess_1, sess_2} for t in mem2.threads.list_threads(user_b))

        hist_1 = mem2.threads.get_thread_history(user_a, sess_1, checkpointer=mem2.checkpointer)
        assert len(hist_1.messages) >= 1

        ltm_a = [m.content for m in mem2.long_term.list_memories(user_a)]
        ltm_b = [m.content for m in mem2.long_term.list_memories(user_b)]
        assert any("ALPHA-999" in c for c in ltm_a)
        assert all("OMEGA-111" not in c for c in ltm_a)
        assert any("OMEGA-111" in c for c in ltm_b)
        assert all("ALPHA-999" not in c for c in ltm_b)

        # Clean up synthetic test records
        for rec in mem2.long_term.list_memories(user_a):
            mem2.long_term.delete_memory(user_a, rec.memory_id)
        for rec in mem2.long_term.list_memories(user_b):
            mem2.long_term.delete_memory(user_b, rec.memory_id)
    finally:
        if mem2.db_manager is not None:
            mem2.db_manager.close()


def test_scenario_14_mcp_discovery_and_execution() -> None:
    """Scenario 14: Real MCP tool discovery and execution via stdio task server."""
    client = ORBITMCPClient.create_default(settings=get_settings(), transport="stdio")
    tools = client.discover_tools("task")
    assert {t.tool_name for t in tools} == {
        "create_task",
        "update_task",
        "list_tasks",
        "complete_task",
    }
    res = client.call_tool(
        MCPCallRequest(
            server_name="task",
            tool_name="create_task",
            arguments={"user_id": "e2e_mcp", "title": "Phase 12 MCP E2E", "priority": "medium"},
        )
    )
    assert res.is_error is False
    assert res.result["task"]["title"] == "Phase 12 MCP E2E"


def test_scenarios_15_16_17_failures_provider_errors_and_invalid_structured_output() -> None:
    """Scenarios 15-17: Middleware failure/timeout recovery, provider errors, and structured validation."""
    settings = get_settings()

    # 15. Timeout & error handling captured cleanly in middleware telemetry
    mw = MiddlewarePipeline(
        config=MiddlewareConfig(execution_timeout_seconds=0.15, retry_max_attempts=1),
        settings=settings,
    )

    def _slow_runner(req: AgentRunRequest) -> AgentResult:
        time.sleep(0.5)
        return AgentResult(agent_name="research_agent", status="completed", summary="late")

    timeout_res = mw.execute_agent(
        agent_name="research_agent",
        request=AgentRunRequest(user_id="e2e_err", instruction="Slow query"),
        runner=_slow_runner,
    )
    assert timeout_res.status == "failed"
    recorded = mw.telemetry.list_metrics(user_id="e2e_err")
    assert len(recorded) == 1
    assert recorded[0].status == "timed_out"

    # 16. Model / provider errors
    empty_settings = Settings(GROQ_API_KEY="")
    empty_factory = LLMFactory(empty_settings)
    with pytest.raises(UnsupportedProviderError):
        empty_factory.create_chat_model(LLMConfig(provider="unknown_provider"))
    with pytest.raises(ProviderNotConfiguredError):
        empty_factory.create_chat_model(LLMConfig(provider="groq"))

    # 17. Invalid / malformed structured output handling: live strict Pydantic schema vs corrupted schema edge
    class _StrictTinySchema(BaseModel):
        answer: str
        score: int

    # Reject malformed structured payload cleanly via Pydantic
    with pytest.raises(ValidationError):
        _StrictTinySchema.model_validate_json('{"answer": "ok", "score": "not_an_int"}')

    live_factory = LLMFactory(settings)
    parsed, _, _ = live_factory.invoke_structured_with_fallback(
        _StrictTinySchema,
        [HumanMessage(content="Return JSON with answer='ok' and score=9.")],
        config=LLMConfig(temperature=0.0, max_tokens=128),
    )
    assert isinstance(parsed, _StrictTinySchema)
    assert parsed.score == 9
