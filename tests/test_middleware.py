"""Phase 8 tests for MiddlewarePipeline, limits, timeouts, retries, safety, and telemetry."""

import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from backend.core.config import get_settings
from backend.core.exceptions import (
    ExecutionTimeoutError,
    RequestValidationError,
    TokenBudgetExceededError,
    ToolExecutionLimitError,
)
from backend.main import create_app
from backend.middleware.pipeline import MiddlewarePipeline
from backend.schemas.agents import AgentResult, AgentRunRequest, ToolExecutionRecord
from backend.schemas.middleware import MiddlewareConfig
from backend.tools.base import ToolExecutionTracker, build_validated_tool


class _SimpleArgs(BaseModel):
    x: int = Field(..., ge=0)


def test_validation_safety_and_token_budget_middleware() -> None:
    cfg = MiddlewareConfig(
        max_input_chars=200,
        request_token_budget=300,
        enable_safety_checks=True,
    )
    mw = MiddlewarePipeline(config=cfg, settings=get_settings())

    uid, cleaned = mw.validation.validate_and_sanitize(
        user_id="alice_1", text="  Hello\x00 ORBIT  "
    )
    assert uid == "alice_1"
    assert cleaned == "Hello ORBIT"

    with pytest.raises(RequestValidationError):
        mw.validation.validate_and_sanitize(user_id="bad user/!", text="hi")

    with pytest.raises(RequestValidationError):
        mw.validation.validate_and_sanitize(user_id="alice", text="x" * 201)

    # Safety middleware blocks destructive patterns
    bad_safety = mw.safety.check_input("Please run rm -rf / on the server.")
    assert bad_safety.allowed is False

    # Safety middleware enforces post-execution approval gate
    res = AgentResult(
        agent_name="action_agent",
        status="completed",
        summary="Drafted email",
        requires_approval=False,
    )
    enforced = mw.safety.enforce_post_execution(
        res,
        [ToolExecutionRecord(tool_name="draft_email", status="success")],
    )
    assert enforced.requires_approval is True
    assert enforced.status == "awaiting_approval"

    # Token budget rejects oversized prompt before calling LLM
    huge_text = " ".join(["token"] * 450)
    with pytest.raises(TokenBudgetExceededError):
        mw.budgets.check_request_budget(
            text=huge_text, model_name="openai/gpt-oss-20b"
        )


def test_tool_limit_timeout_and_retry_middleware() -> None:
    # 1. Tool execution limit
    tracker = ToolExecutionTracker(max_calls=2)
    t = build_validated_tool(
        name="inc",
        description="Increment",
        args_schema=_SimpleArgs,
        func=lambda x: x + 1,
        tracker=tracker,
    )
    t.invoke({"x": 1})
    t.invoke({"x": 2})
    with pytest.raises(ToolExecutionLimitError):
        t.invoke({"x": 3})

    # 2. Execution timeout
    cfg = MiddlewareConfig(
        execution_timeout_seconds=0.15,
        retry_max_attempts=3,
        retry_base_delay_seconds=0.01,
    )
    mw = MiddlewarePipeline(config=cfg, settings=get_settings())

    def _slow_call() -> str:
        time.sleep(0.5)
        return "done"

    with pytest.raises(ExecutionTimeoutError):
        mw.timeouts.run_with_timeout("slow_agent", _slow_call)

    # 3. Retry policy retries transient errors and skips validation errors
    state = {"n": 0}

    def _flaky() -> str:
        state["n"] += 1
        if state["n"] < 2:
            raise RuntimeError("transient glitch")
        return "recovered"

    val, attempts = mw.retry.execute("flaky_op", _flaky)
    assert val == "recovered"
    assert attempts == 2

    with pytest.raises(RequestValidationError):
        mw.retry.execute("bad_req", lambda: (_ for _ in ()).throw(RequestValidationError("nope")))


def test_middleware_pipeline_telemetry_timeout_and_api() -> None:
    cfg = MiddlewareConfig(
        execution_timeout_seconds=0.2,
        retry_max_attempts=1,
    )
    mw = MiddlewarePipeline(config=cfg, settings=get_settings())

    ok_res = mw.execute_agent(
        agent_name="test_agent",
        request=AgentRunRequest(user_id="mw_user", instruction="Summarize status"),
        runner=lambda req: AgentResult(
            agent_name="test_agent",
            status="completed",
            summary="All good.",
            model_used="openai/gpt-oss-20b",
            tool_executions=[ToolExecutionRecord(tool_name="ping", status="success")],
        ),
    )
    assert ok_res.status == "completed"

    # Timed-out runner returns failed AgentResult and records timed_out metric
    timeout_res = mw.execute_agent(
        agent_name="slow_agent",
        request=AgentRunRequest(user_id="mw_user", instruction="Take too long"),
        runner=lambda req: (time.sleep(0.5), AgentResult(agent_name="slow_agent", status="completed", summary="late"))[1],
    )
    assert timeout_res.status == "failed"
    assert timeout_res.metadata.get("timed_out") is True

    summary = mw.telemetry.summarize(user_id="mw_user")
    assert summary.total_executions == 2
    assert summary.succeeded == 1
    assert summary.failed == 1
    assert summary.total_tool_calls == 1

    # Metrics API endpoints
    client = TestClient(create_app())
    cfg_resp = client.get("/api/v1/metrics/middleware/config")
    assert cfg_resp.status_code == 200
    assert cfg_resp.json()["max_tool_calls_per_run"] >= 1

    exec_resp = client.get("/api/v1/metrics/executions")
    assert exec_resp.status_code == 200

    sum_resp = client.get("/api/v1/metrics/summary")
    assert sum_resp.status_code == 200


def test_summarization_middleware_compresses_long_history() -> None:
    cfg = MiddlewareConfig(
        summarization_trigger_tokens=100,
        summarization_keep_messages=2,
    )
    mw = MiddlewarePipeline(config=cfg, settings=get_settings())
    lc_mw = mw.summarization.build_langchain_middleware()
    assert lc_mw is not None

    messages = [
        HumanMessage(
            content=(
                "Project ORBIT uses FastAPI, Pydantic v2, and ChromaDB with all-MiniLM-L6-v2 "
                "embeddings for hybrid semantic and keyword document vector search across user files."
            )
        ),
        AIMessage(
            content=(
                "Noted: FastAPI gateway, Pydantic validation, and ChromaDB hybrid RAG retrieval "
                "using sentence-transformers/all-MiniLM-L6-v2 are configured for knowledge queries."
            )
        ),
        HumanMessage(
            content=(
                "We also configured PostgreSQL checkpoints via LangGraph PostgresSaver plus a separate "
                "user-isolated long-term memory table with automatic thread switching."
            )
        ),
        AIMessage(
            content=(
                "Understood: PostgreSQL handles short-term LangGraph thread state persistence and "
                "long-term memory retrieval with strict user_id scoping."
            )
        ),
        HumanMessage(content="What is the next milestone after middleware reliability checks?"),
        AIMessage(content="Moving to Phase 9 autonomous writing and revision once approved."),
    ]
    compressed, did_summarize = mw.summarization.compress_messages_if_needed(messages)
    assert did_summarize is True
    assert compressed[0].type == "system"
    assert len(compressed) == 3  # 1 summary + 2 kept messages


def test_effort_model_router_balances_cost_and_capability() -> None:
    from backend.core.model_router import QUERY_TYPE_BUDGETS, select_model_for_effort

    cfg = get_settings()
    # Every ORBIT query type has an explicit token & iteration budget
    for qtype in (
        "chat",
        "memory_recall",
        "task_action",
        "knowledge_rag",
        "web_research",
        "content_creation",
        "multi_step",
    ):
        assert qtype in QUERY_TYPE_BUDGETS
        prof = select_model_for_effort("auto", prompt="hello", intent=qtype, settings=cfg)
        assert prof.max_tokens > 0
        assert prof.request_token_budget >= 4000
        assert 2 <= prof.max_iterations <= 5

    # Conversational queries use tight token cap & economical model with low reasoning overhead
    chat_prof = select_model_for_effort("auto", prompt="hi there", intent="chat", settings=cfg)
    assert chat_prof.model == cfg.orbit_fallback_model
    assert chat_prof.max_tokens == 768
    assert chat_prof.groq_reasoning_effort == "low"

    fast = select_model_for_effort("low", prompt="hi", settings=cfg)
    assert fast.model == cfg.orbit_fallback_model
    assert fast.max_tokens <= 768
    assert fast.groq_reasoning_effort == "low"

    bal = select_model_for_effort("medium", prompt="Summarize Drive Details", settings=cfg)
    assert bal.model == cfg.orbit_fallback_model
    assert bal.max_tokens <= 1024

    deep = select_model_for_effort("high", prompt="hi", settings=cfg)
    assert deep.model == cfg.orbit_default_model
    assert deep.max_tokens >= 1536

    auto_simple = select_model_for_effort(
        "auto", prompt="What is in Drive Details.pdf?", intent="knowledge_rag", settings=cfg
    )
    assert auto_simple.model == cfg.orbit_fallback_model

    auto_complex = select_model_for_effort(
        "auto",
        prompt="Analyze my CV and tell me what skills I am missing for an AI Engineer role",
        intent="knowledge_rag",
        settings=cfg,
    )
    assert auto_complex.model == cfg.orbit_default_model


def test_execution_telemetry_persists_across_postgres_restart() -> None:
    from uuid import uuid4

    from backend.core.token_tracker import TokenEngine
    from backend.database.postgres import PostgresDatabaseManager
    from backend.middleware.telemetry import ExecutionTelemetryStore
    from backend.schemas.middleware import AgentExecutionMetric

    settings = get_settings()
    if settings.orbit_persistence_backend != "postgres" or settings.database_url is None:
        pytest.skip("PostgreSQL not configured in test environment.")

    uid = f"telemetry_persist_{uuid4().hex[:8]}"
    db1 = PostgresDatabaseManager(settings=settings)
    try:
        store1 = ExecutionTelemetryStore(db_manager=db1)
        store1.record(
            AgentExecutionMetric(
                agent_name="knowledge_agent",
                user_id=uid,
                status="completed",
                model_used="openai/gpt-oss-20b",
                duration_ms=420.5,
                tool_calls=1,
                estimated_tokens=640,
                estimated_cost_usd=0.00011,
            )
        )
    finally:
        db1.close()

    db2 = PostgresDatabaseManager(settings=settings)
    try:
        store2 = ExecutionTelemetryStore(db_manager=db2)
        rows = store2.list_metrics(user_id=uid, limit=10)
        assert len(rows) == 1
        assert rows[0].model_used == "openai/gpt-oss-20b"
        assert rows[0].estimated_tokens == 640

        usage = store2.summarize_usage_today(
            user_id=uid, settings=settings, token_engine=TokenEngine()
        )
        assert usage["requests_today"] == 1
        assert usage["tokens_today"] == 640
    finally:
        try:
            with db2.get_pool().connection() as conn:
                conn.execute(
                    "DELETE FROM orbit_execution_metrics WHERE user_id = %s",
                    (uid,),
                )
        finally:
            db2.close()


def test_knowledge_tools_use_compact_default_budgets() -> None:
    from backend.tools.knowledge_tools import _ReadDocArgs, _SearchDocsArgs
    from backend.tools.research_tools import _FetchPageArgs

    s_args = _SearchDocsArgs(query="skills")
    r_args = _ReadDocArgs(filename="CV.pdf")
    f_args = _FetchPageArgs(url="https://example.com")
    assert s_args.top_k == 3
    assert r_args.max_chars == 2800
    assert f_args.max_chars == 1800


def test_intent_greeting_fast_path_skips_llm() -> None:
    from backend.classifiers.intent import IntentAndTopicClassifier

    clf = IntentAndTopicClassifier(settings=get_settings())
    res = clf.classify("hi")
    assert res.intent == "chat"
    assert res.used_fallback is False
    assert res.confidence >= 0.9

    from backend.core.llm_factory import _extract_json_object

    parsed = _extract_json_object('<think>deciding intent...</think>{"intent": "chat", "topic": "general"}')
    assert parsed["intent"] == "chat"
