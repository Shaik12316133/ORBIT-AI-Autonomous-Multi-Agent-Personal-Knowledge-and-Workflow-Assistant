"""Tests for Phase 6 LangGraph Supervisor, parallel Send, approval checkpoints, and error recovery."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.agents.supervisor import SupervisorAgent
from backend.core.config import get_settings
from backend.graphs.main_graph import OrbitMultiAgentWorkflow
from backend.graphs.state import OrbitSupervisorState, turn_list_reducer
from backend.main import create_app
from backend.rag.embeddings import EmbeddingService
from backend.rag.retrieval import RAGService
from backend.rag.vectorstore import KnowledgeVectorStore
from backend.schemas.agents import AgentResult, AgentRunRequest
from backend.schemas.rag import IngestTextRequest
from backend.schemas.workflow import (
    AgentDelegation,
    SupervisorDecision,
    WorkflowResumeRequest,
    WorkflowRunRequest,
)


def _base_state(**overrides) -> OrbitSupervisorState:
    state: OrbitSupervisorState = {
        "messages": [],
        "user_id": "u1",
        "session_id": "s1",
        "thread_id": "u1:s1",
        "user_input": "Test request",
        "reference_date": "2026-12-10",
        "max_steps": 6,
        "step_count": 0,
        "memory_context": {},
        "sentiment": {},
        "classification": {},
        "task_plan": {"intent": "web_research", "recommended_agents": ["research_agent"]},
        "supervisor_action": "",
        "pending_delegations": [],
        "current_delegation": {},
        "agent_results": [],
        "errors": [],
        "trace": [],
        "approval_payload": None,
        "approval_resolution": None,
        "validation_summary": "",
        "final_response": "",
        "status": "completed",
    }
    state.update(overrides)
    return state


def test_turn_list_reducer_and_supervisor_guardrails() -> None:
    merged = turn_list_reducer([{"a": 1}], [{"b": 2}])
    assert merged == [{"a": 1}, {"b": 2}]
    reset = turn_list_reducer(merged, [{"__reset__": True}, {"c": 3}])
    assert reset == [{"c": 3}]

    sup = SupervisorAgent(settings=get_settings())

    capped = sup.decide(_base_state(step_count=6, max_steps=6))
    assert capped.action == "validate_and_finish"

    approval_needed = sup.decide(
        _base_state(
            agent_results=[
                {
                    "agent_name": "action_agent",
                    "status": "awaiting_approval",
                    "requires_approval": True,
                    "summary": "Email drafted",
                }
            ]
        )
    )
    assert approval_needed.action == "request_approval"


def test_graph_parallel_send_approval_interrupt_and_error_recovery(tmp_path: Path) -> None:
    """Verify LangGraph Send parallel dispatch, interrupt/resume, and all-failed recovery
    using real RAG vector search without consuming Groq quota on routing plumbing."""
    settings = get_settings()
    emb = EmbeddingService(settings)
    store = KnowledgeVectorStore(
        persist_directory=tmp_path / "wf_chroma",
        collection_name="wf_parallel_unit",
        embedding_service=emb,
        settings=settings,
    )
    rag = RAGService(settings=settings, embedding_service=emb, vectorstore=store)
    rag.ingest_text(
        IngestTextRequest(
            user_id="par_user",
            filename="internal_spec.md",
            content="Internal Spec SPEC-9: ORBIT requires PostgreSQL checkpointers for production.",
        )
    )

    class _LocalRAGProbeAgent:
        name = "knowledge_agent"

        def run(self, request: AgentRunRequest) -> AgentResult:
            from backend.schemas.rag import RAGSearchRequest

            hits = rag.semantic_search(
                RAGSearchRequest(user_id=request.user_id, query=request.instruction, top_k=2)
            )
            return AgentResult(
                agent_name="knowledge_agent",
                status="completed",
                summary=hits[0].content if hits else "No hits",
                findings=[h.content for h in hits],
                sources=[f"{h.filename}#page={h.page}" for h in hits],
            )

    class _LocalResearchProbeAgent:
        name = "research_agent"

        def run(self, request: AgentRunRequest) -> AgentResult:
            return AgentResult(
                agent_name="research_agent",
                status="completed",
                summary="LangGraph PostgresSaver provides database-backed checkpoints.",
                findings=["Supports thread_id checkpointing"],
                sources=["https://langchain-ai.github.io/langgraph/"],
            )

    class _LocalActionApprovalAgent:
        name = "action_agent"

        def run(self, request: AgentRunRequest) -> AgentResult:
            return AgentResult(
                agent_name="action_agent",
                status="awaiting_approval",
                summary="Drafted email to hotel requesting quotation.",
                requires_approval=True,
                next_action="Approve email send",
            )

    class _ParallelThenApprovalWorkflow(OrbitMultiAgentWorkflow):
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
                    "intent": "multi_step",
                    "confidence": 0.9,
                    "candidate_scores": {},
                    "topic": "technology",
                    "topic_confidence": 0.9,
                    "used_fallback": False,
                    "strategy": "nli_zero_shot",
                },
                "task_plan": {
                    "intent": "multi_step",
                    "sentiment": "neutral",
                    "topic": "technology",
                    "objective": "Parallel knowledge+research then approval",
                    "subtasks": ["Search docs", "Search web", "Draft email"],
                    "recommended_agents": ["knowledge_agent", "research_agent", "action_agent"],
                    "entities": [],
                    "tasks": [],
                    "requires_approval": True,
                    "confidence": 0.9,
                },
                "trace": ["classify_and_plan(multi_step)"],
            }

        def _persist_memory_node(self, state: OrbitSupervisorState) -> dict:
            return {"trace": ["persist_memory"]}

    class _SeqParallelSupervisor(SupervisorAgent):
        def decide(self, state: OrbitSupervisorState) -> SupervisorDecision:
            results = state.get("agent_results", [])
            ran = {r.get("agent_name") for r in results}
            if not ran:
                return SupervisorDecision(
                    action="delegate",
                    delegations=[
                        AgentDelegation(
                            agent_name="knowledge_agent",
                            subtask_instruction="SPEC-9 PostgreSQL requirements",
                        ),
                        AgentDelegation(
                            agent_name="research_agent",
                            subtask_instruction="LangGraph PostgresSaver docs",
                        ),
                    ],
                    reasoning="Run knowledge and research in parallel via Send.",
                )
            if "action_agent" not in ran:
                return SupervisorDecision(
                    action="delegate",
                    delegations=[
                        AgentDelegation(
                            agent_name="action_agent",
                            subtask_instruction="Draft follow-up email",
                        )
                    ],
                    reasoning="Sequential handoff to action_agent.",
                )
            if any(r.get("requires_approval") for r in results) and state.get("approval_resolution") is None:
                return SupervisorDecision(
                    action="request_approval",
                    delegations=[],
                    reasoning="Pause for human approval.",
                )
            return SupervisorDecision(
                action="validate_and_finish",
                delegations=[],
                reasoning="All steps complete.",
            )

    wf = _ParallelThenApprovalWorkflow(
        settings=settings,
        rag_service=rag,
        supervisor=_SeqParallelSupervisor(settings=settings),
        knowledge_agent=_LocalRAGProbeAgent(),  # type: ignore[arg-type]
        research_agent=_LocalResearchProbeAgent(),  # type: ignore[arg-type]
        action_agent=_LocalActionApprovalAgent(),  # type: ignore[arg-type]
    )

    paused = wf.run(
        WorkflowRunRequest(
            user_id="par_user",
            session_id="par-appr-1",
            message="Check SPEC-9, check LangGraph docs, and draft email.",
        )
    )
    assert paused.status == "awaiting_approval"
    assert {r.agent_name for r in paused.agent_results} == {
        "knowledge_agent",
        "research_agent",
        "action_agent",
    }
    assert "internal_spec.md#page=1" in paused.sources
    assert wf.get_state("par_user", "par-appr-1").is_interrupted is True

    resumed = wf.resume(
        WorkflowResumeRequest(
            user_id="par_user",
            session_id="par-appr-1",
            approved=True,
            note="Approved in test.",
        )
    )
    assert resumed.status == "completed"
    assert resumed.approval_resolution == {"approved": True, "note": "Approved in test."}
    assert "APPROVED" in resumed.final_response

    # All-failed agent scenario marks workflow status == 'failed'
    class _FailingAgent:
        name = "research_agent"

        def run(self, request: AgentRunRequest) -> AgentResult:
            return AgentResult(
                agent_name="research_agent",
                status="failed",
                summary="Upstream network unreachable.",
            )

    class _OnlyResearchSupervisor(SupervisorAgent):
        def decide(self, state: OrbitSupervisorState) -> SupervisorDecision:
            if not state.get("agent_results"):
                return SupervisorDecision(
                    action="delegate",
                    delegations=[
                        AgentDelegation(
                            agent_name="research_agent",
                            subtask_instruction="Search web",
                        )
                    ],
                    reasoning="Delegate",
                )
            return SupervisorDecision(
                action="validate_and_finish",
                delegations=[],
                reasoning="Check failure propagation",
            )

    err_wf = _ParallelThenApprovalWorkflow(
        settings=settings,
        supervisor=_OnlyResearchSupervisor(settings=settings),
        research_agent=_FailingAgent(),  # type: ignore[arg-type]
    )
    err_res = err_wf.run(
        WorkflowRunRequest(
            user_id="err_user",
            session_id="err-1",
            message="Search web",
        )
    )
    assert err_res.status == "failed"
    assert "result_validation(all_failed)" in err_res.trace
    assert "{'error':" not in err_res.final_response
    assert "could not be reached" in err_res.final_response.lower()

    humanized = OrbitMultiAgentWorkflow._humanize_failure_message(
        [
            "knowledge_agent: Execution of 'knowledge_agent' timed out after 60.00s.",
            "research_agent: Agent execution failed: Error code: 401 - {'error': {'message': 'Invalid API Key', 'code': 'invalid_api_key'}}",
        ]
    )
    assert "{'error'" not in humanized
    assert "api key" in humanized.lower()
    assert "timed out" in humanized.lower()

    # Citation artifact stripping & ChatGPT-style thread title upgrades
    from backend.agents.base import BaseSpecialistAgent
    from backend.memory.thread_manager import ThreadManager

    cleaned_answer = BaseSpecialistAgent._sanitize_final_text(
        "Required skills include Python and SQL 【search_user_documents†0】 search_user_documents†1】."
    )
    assert "†" not in cleaned_answer
    assert "search_user_documents" not in cleaned_answer
    assert "Python and SQL." in cleaned_answer

    derived_title = OrbitMultiAgentWorkflow._derive_thread_title(
        "What skills are required for the campus placement drive? [User attached document(s): Drive Details.pdf]"
    )
    assert "Drive Details.pdf" not in derived_title
    assert "skills are required" in derived_title.lower()
    assert ThreadManager._merge_title("Session chat_216bc678", derived_title) == derived_title
    assert ThreadManager._merge_title("Existing Custom Title", "Second turn message") == "Existing Custom Title"

    # Zero-LLM TaskPlan fast-path + exact usage_metadata capture
    from langchain_core.messages import AIMessage
    from backend.classifiers.task_planner import StructuredTaskPlanner
    from backend.schemas.planning import IntentResult, SentimentResult

    fast_planner = StructuredTaskPlanner(settings=get_settings())
    fast_plan = fast_planner.build_plan(
        "What skills are listed in my uploaded Drive Details PDF?",
        sentiment=SentimentResult(sentiment="neutral", confidence=0.9, urgency="low", strategy="hf_nli_pipeline"),
        classification=IntentResult(intent="knowledge_rag", confidence=0.9, topic="research", topic_confidence=0.9, strategy="nli_zero_shot"),
    )
    assert fast_plan.recommended_agents == ["knowledge_agent"]
    assert fast_plan.requires_approval is False

    in_tok, out_tok = BaseSpecialistAgent._extract_token_usage(
        [AIMessage(content="ok", usage_metadata={"input_tokens": 520, "output_tokens": 110, "total_tokens": 630})]
    )
    assert (in_tok, out_tok) == (520, 110)

    # Multi-doc CV prompts route directly to knowledge_rag / knowledge_agent instead of chat or content_agent
    import chromadb

    cv_store = KnowledgeVectorStore(
        persist_directory=tmp_path / "cv_route_chroma",
        collection_name="cv_route_col",
        embedding_service=emb,
        settings=settings,
        client=chromadb.EphemeralClient(),
    )
    cv_rag = RAGService(settings=settings, embedding_service=emb, vectorstore=cv_store)
    cv_rag.ingest_text(
        IngestTextRequest(
            user_id="cv_route_user",
            filename="Candidate_CV.md",
            content="Skills: Python, FastAPI, PostgreSQL.",
        )
    )
    cv_wf = OrbitMultiAgentWorkflow(settings=settings, rag_service=cv_rag)
    for query in (
        "analyze my CV and tell me what skills i am missing out to apply for the AI Engineer role",
        "i have already attached the CV",
        "how is RAG implemented in this",
    ):
        state_in = _base_state(user_id="cv_route_user", user_input=query)
        planned = cv_wf._classify_and_plan_node(state_in)
        assert planned["classification"]["intent"] == "knowledge_rag"
        assert planned["task_plan"]["recommended_agents"] == ["knowledge_agent"]


def test_live_workflow_approval_interrupt_and_resume_and_api() -> None:
    client = TestClient(create_app())

    run_resp = client.post(
        "/api/v1/workflows/run",
        json={
            "user_id": "wf_api_user",
            "session_id": "wf-appr-1",
            "message": "Create a task to follow up with Grand Hotel tomorrow and draft an email to reservations@hotel.example asking for a revised quotation.",
            "reference_date": "2026-12-10",
            "max_steps": 5,
        },
    )
    assert run_resp.status_code == 200
    body = run_resp.json()
    assert body["status"] == "awaiting_approval"
    assert body["pending_approval"] is not None

    state_resp = client.get(
        "/api/v1/workflows/wf-appr-1/state",
        params={"user_id": "wf_api_user"},
    )
    assert state_resp.status_code == 200
    assert state_resp.json()["is_interrupted"] is True

    resume_resp = client.post(
        "/api/v1/workflows/resume",
        json={
            "user_id": "wf_api_user",
            "session_id": "wf-appr-1",
            "approved": True,
            "note": "Approved for sending.",
        },
    )
    assert resume_resp.status_code == 200
    resumed = resume_resp.json()
    assert resumed["status"] == "completed"
    assert resumed["approval_resolution"]["approved"] is True
    assert "APPROVED" in resumed["final_response"]
