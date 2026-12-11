"""End-to-end tests for the ORBIT MVP Orchestrator, pipelines, and universal state memory."""

from fastapi.testclient import TestClient

from backend.core.config import get_settings
from backend.graphs.mvp_orchestrator import OrbitMVPOrchestrator
from backend.main import create_app
from backend.schemas.orchestrator import OrbitRunRequest


def test_mvp_orchestrator_action_and_content_pipelines() -> None:
    orchestrator = OrbitMVPOrchestrator(settings=get_settings())

    # 1. Action pipeline: task extraction + email draft + approval gate
    action_res = orchestrator.run(
        OrbitRunRequest(
            user_id="mvp_tester",
            session_id="sess-action",
            message="Remind me to follow up with the hotel tomorrow and prepare an email requesting a revised quotation.",
            reference_date="2026-12-10",
        )
    )
    assert action_res.active_route == "action"
    assert action_res.requires_approval is True
    assert action_res.pipeline_outputs[0].pipeline_name == "action_pipeline"
    assert action_res.pipeline_outputs[0].status == "awaiting_approval"
    assert action_res.model_used in {
        get_settings().orbit_default_model,
        get_settings().orbit_fallback_model,
        get_settings().orbit_secondary_fallback_model,
    }
    assert "load_memory" in action_res.pipeline_trace
    assert "persist_memory" in action_res.pipeline_trace

    # 2. Content pipeline: structured outline + draft + self-review
    content_res = orchestrator.run(
        OrbitRunRequest(
            user_id="mvp_tester",
            session_id="sess-content",
            message="Write a concise technical article explaining the benefits of structured outputs in LLM agents.",
            reference_date="2026-12-10",
        )
    )
    assert content_res.active_route == "content"
    assert content_res.pipeline_outputs[0].pipeline_name == "content_pipeline"
    assert "review_score" in content_res.pipeline_outputs[0].structured_data


def test_mvp_orchestrator_universal_cross_thread_state_memory() -> None:
    orchestrator = OrbitMVPOrchestrator(settings=get_settings())

    # Session A establishes durable project decision
    res_a = orchestrator.run(
        OrbitRunRequest(
            user_id="alice_mvp",
            session_id="thread-alpha",
            message="For Project Helios, we decided to use FastAPI and LangGraph as our core backend stack. Acknowledge concisely.",
            reference_date="2026-12-10",
        )
    )
    assert res_a.thread_id == "alice_mvp:thread-alpha"

    # Session B (completely different thread_id) recalls Project Helios from UniversalStateMemory
    res_b = orchestrator.run(
        OrbitRunRequest(
            user_id="alice_mvp",
            session_id="thread-beta",
            message="Which backend stack technologies did we decide to use for Project Helios?",
            reference_date="2026-12-10",
        )
    )
    assert res_b.thread_id == "alice_mvp:thread-beta"
    assert "FastAPI" in res_b.final_response or "LangGraph" in res_b.final_response

    # User isolation: bob_mvp has clean empty memory & thread state
    bob_mem = orchestrator.get_user_memory("bob_mvp")
    assert bob_mem.active_projects == []
    assert bob_mem.key_decisions == []

    alice_state = orchestrator.get_thread_state("alice_mvp", "thread-alpha")
    assert alice_state.message_count >= 2


def test_mvp_orbit_api_endpoints() -> None:
    client = TestClient(create_app())

    run_resp = client.post(
        "/api/v1/orbit/run",
        json={
            "user_id": "api_mvp_user",
            "session_id": "api-thread-1",
            "message": "Research and compare LangGraph and CrewAI workflows concisely.",
            "reference_date": "2026-12-10",
        },
    )
    assert run_resp.status_code == 200
    body = run_resp.json()
    assert body["active_route"] in {"research", "conversational"}
    assert body["model_used"] in {
        get_settings().orbit_default_model,
        get_settings().orbit_fallback_model,
        get_settings().orbit_secondary_fallback_model,
    }

    state_resp = client.get(
        "/api/v1/orbit/state/api-thread-1",
        params={"user_id": "api_mvp_user"},
    )
    assert state_resp.status_code == 200
    assert state_resp.json()["message_count"] >= 2

    mem_resp = client.get(
        "/api/v1/orbit/memory",
        params={"user_id": "api_mvp_user"},
    )
    assert mem_resp.status_code == 200
    assert mem_resp.json()["user_id"] == "api_mvp_user"
