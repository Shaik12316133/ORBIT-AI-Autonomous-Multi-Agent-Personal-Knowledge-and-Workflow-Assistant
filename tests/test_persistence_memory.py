"""Phase 7 tests: InMemory/PostgreSQL checkpointers, thread switching, LTM search, and restarts."""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore

from backend.agents.supervisor import SupervisorAgent
from backend.core.config import get_settings
from backend.core.exceptions import MemoryNotFoundError, SessionNotFoundError
from backend.graphs.main_graph import OrbitMultiAgentWorkflow
from backend.graphs.state import OrbitSupervisorState
from backend.main import create_app
from backend.memory.checkpointer import CheckpointerFactory
from backend.memory.state_memory import UniversalStateMemory
from backend.schemas.memory import (
    CreateMemoryRequest,
    MemorySearchRequest,
    UpdateMemoryRequest,
)
from backend.schemas.workflow import SupervisorDecision, WorkflowRunRequest


def test_checkpointer_factory_memory_and_summarization_middleware() -> None:
    settings = get_settings()
    mem_factory = CheckpointerFactory(backend="memory", settings=settings)
    assert isinstance(mem_factory.create_checkpointer(), InMemorySaver)
    assert isinstance(mem_factory.create_store(), InMemoryStore)

    mw = CheckpointerFactory.build_summarization_middleware(
        settings=settings, trigger_tokens=500, keep_messages=4
    )
    assert isinstance(mw, SummarizationMiddleware)


def test_postgres_persistence_across_restarts_and_user_isolation() -> None:
    """Verify thread checkpoints, switching, and LTM survive closing/reopening Postgres pool."""
    settings = get_settings()
    if settings.database_url is None or not settings.database_url.get_secret_value().strip():
        pytest.fail("DATABASE_URL must be configured to test PostgreSQL persistence.")

    tag = uuid4().hex[:8]
    user_a = f"pg_user_a_{tag}"
    user_b = f"pg_user_b_{tag}"
    sess_1 = f"sess_one_{tag}"
    sess_2 = f"sess_two_{tag}"

    class _ChatOnlySupervisor(SupervisorAgent):
        def decide(self, state: OrbitSupervisorState) -> SupervisorDecision:
            return SupervisorDecision(
                action="validate_and_finish",
                delegations=[],
                reasoning="Direct checkpoint persistence test.",
            )

    class _DeterministicCheckpointWorkflow(OrbitMultiAgentWorkflow):
        def _classify_and_plan_node(self, state: OrbitSupervisorState) -> dict:
            return {
                "sentiment": {
                    "sentiment": "neutral",
                    "confidence": 0.9,
                    "scores": {"neutral": 0.9},
                    "urgency": "low",
                    "strategy": "hf_nli_pipeline",
                },
                "classification": {
                    "intent": "chat",
                    "confidence": 0.95,
                    "candidate_scores": {},
                    "topic": "technology",
                    "topic_confidence": 0.9,
                    "used_fallback": False,
                    "strategy": "nli_zero_shot",
                },
                "task_plan": {
                    "intent": "chat",
                    "sentiment": "neutral",
                    "topic": "technology",
                    "objective": "Record turn in Postgres checkpointer",
                    "subtasks": ["Respond concisely"],
                    "recommended_agents": [],
                    "entities": [],
                    "tasks": [],
                    "requires_approval": False,
                    "confidence": 0.95,
                },
                "trace": ["classify_and_plan(chat)"],
            }

        def _result_validation_node(self, state: OrbitSupervisorState) -> dict:
            reply = f"Recorded: {state['user_input']}"
            return {
                "status": "completed",
                "validation_summary": "Validated.",
                "final_response": reply,
                "trace": ["result_validation(deterministic)"],
            }

        def _persist_memory_node(self, state: OrbitSupervisorState) -> dict:
            from langchain_core.messages import AIMessage

            self._memory.threads.upsert_thread(
                user_id=state["user_id"],
                session_id=state["session_id"],
                message_count=len(state.get("messages", [])) + 1,
                activate=True,
            )
            return {
                "memory_context": self._memory.format_memory_context(state["user_id"]),
                "messages": [AIMessage(content=state.get("final_response", ""))],
                "trace": ["persist_memory"],
            }

    # --- Phase A: Application Lifecycle #1 ---
    mem1 = UniversalStateMemory(backend="postgres", settings=settings)
    assert isinstance(mem1.checkpointer, PostgresSaver)
    assert isinstance(mem1.store, PostgresStore)
    assert mem1.db_manager is not None and mem1.db_manager.health_check() is True

    wf1 = _DeterministicCheckpointWorkflow(
        settings=settings,
        state_memory=mem1,
        supervisor=_ChatOnlySupervisor(settings=settings),
    )
    wf1.run(
        WorkflowRunRequest(
            user_id=user_a,
            session_id=sess_1,
            message="My favorite database is PostgreSQL.",
        )
    )
    wf1.run(
        WorkflowRunRequest(
            user_id=user_a,
            session_id=sess_2,
            message="Remember Project ORBIT uses FastAPI.",
        )
    )

    m1 = mem1.long_term.create_or_upsert(
        CreateMemoryRequest(
            user_id=user_a,
            category="preference",
            content="User prefers PostgreSQL for workflow checkpointing.",
            importance=0.9,
            source_thread_id=mem1.build_thread_id(user_a, sess_1),
        )
    )
    # Deduplication check: identical content updates rather than creating a second row
    m1_dup = mem1.long_term.create_or_upsert(
        CreateMemoryRequest(
            user_id=user_a,
            category="preference",
            content="User prefers PostgreSQL for workflow checkpointing.",
            importance=0.95,
        )
    )
    assert m1_dup.memory_id == m1.memory_id

    mem1.db_manager.close()

    # --- Phase B: Simulated Application Restart (Brand-New Pool & Instances) ---
    mem2 = UniversalStateMemory(backend="postgres", settings=settings)
    try:
        threads_a = mem2.threads.list_threads(user_a)
        assert {t.session_id for t in threads_a} == {sess_1, sess_2}

        # Switch active thread from sess_2 back to sess_1
        switched = mem2.threads.switch_active_thread(user_a, sess_1)
        assert switched.is_active is True

        # Retrieve persisted messages from PostgresSaver checkpointer
        hist = mem2.threads.get_thread_history(
            user_a, sess_1, checkpointer=mem2.checkpointer
        )
        assert len(hist.messages) >= 2
        assert any("PostgreSQL" in m.content for m in hist.messages)

        # Long-term memory semantic search after restart
        hits = mem2.long_term.search_relevant(
            MemorySearchRequest(
                user_id=user_a,
                query="Which database does the user prefer for checkpoints?",
                top_k=3,
            )
        )
        assert len(hits) == 1
        assert "PostgreSQL" in hits[0].memory.content

        # Strict cross-user isolation
        assert mem2.threads.list_threads(user_b) == []
        assert mem2.long_term.list_memories(user_b) == []

        with pytest.raises(SessionNotFoundError):
            mem2.threads.switch_active_thread(user_b, sess_1)

        with pytest.raises(MemoryNotFoundError):
            mem2.long_term.delete_memory(user_b, m1.memory_id)

        # Update and delete rules for owning user
        updated = mem2.long_term.update_memory(
            m1.memory_id,
            UpdateMemoryRequest(
                user_id=user_a,
                content="User strongly prefers PostgreSQL 19 for checkpoints.",
            ),
        )
        assert "PostgreSQL 19" in updated.content

        deleted = mem2.long_term.delete_memory(user_a, m1.memory_id)
        assert deleted.memory_id == m1.memory_id
        assert mem2.long_term.list_memories(user_a) == []
    finally:
        # Clean up test threads/checkpoints from orbit_ai
        for sid in (sess_1, sess_2):
            try:
                mem2.threads.delete_thread(
                    user_a, sid, checkpointer=mem2.checkpointer
                )
            except SessionNotFoundError:
                pass
        if mem2.db_manager is not None:
            mem2.db_manager.close()


def test_memory_api_crud_search_and_isolation() -> None:
    tag = uuid4().hex[:8]
    uid1 = f"api_mem_1_{tag}"
    uid2 = f"api_mem_2_{tag}"

    with TestClient(create_app()) as client:
        # Create memory for uid1
        create_resp = client.post(
            "/api/v1/memory/items",
            json={
                "user_id": uid1,
                "category": "project",
                "content": "Building ORBIT AI multi-agent assistant with LangGraph.",
                "importance": 0.85,
            },
        )
        assert create_resp.status_code == 201
        mem_id = create_resp.json()["memory_id"]

        # uid2 cannot see or delete uid1's memory
        list_u2 = client.get("/api/v1/memory/items", params={"user_id": uid2})
        assert list_u2.status_code == 200
        assert list_u2.json() == []

        del_u2 = client.delete(f"/api/v1/memory/items/{mem_id}", params={"user_id": uid2})
        assert del_u2.status_code == 404

        # Semantic search for uid1
        search_resp = client.post(
            "/api/v1/memory/items/search",
            json={"user_id": uid1, "query": "LangGraph project", "top_k": 3},
        )
        assert search_resp.status_code == 200
        assert len(search_resp.json()) == 1

        # Update & cleanup
        patch_resp = client.patch(
            f"/api/v1/memory/items/{mem_id}",
            json={"user_id": uid1, "importance": 0.95},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["importance"] == pytest.approx(0.95)

        del_u1 = client.delete(f"/api/v1/memory/items/{mem_id}", params={"user_id": uid1})
        assert del_u1.status_code == 200


def test_long_term_memory_heuristic_retention_captures_user_goals_and_prefs() -> None:
    from backend.memory.long_term_store import LongTermMemoryManager

    goal_hits = LongTermMemoryManager._heuristic_extract_candidates(
        "I am preparing for the Infosys campus placement drive next week."
    )
    assert len(goal_hits) == 1
    assert goal_hits[0].category == "project"
    assert goal_hits[0].importance >= 0.45

    pref_hits = LongTermMemoryManager._heuristic_extract_candidates(
        "Please remember I prefer concise Python code examples."
    )
    assert len(pref_hits) == 1
    assert pref_hits[0].importance >= 0.45
