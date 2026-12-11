"""Observability, execution metrics, redacted logs, and runtime settings endpoints."""

from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from backend.api.dependencies import (
    get_app_settings,
    get_middleware_pipeline,
    get_token_engine,
)
from backend.core.config import Settings
from backend.core.logging import get_recent_logs
from backend.core.token_tracker import TokenEngine
from backend.middleware.pipeline import MiddlewarePipeline
from backend.schemas.middleware import (
    AgentExecutionMetric,
    ExecutionMetricsSummary,
    MiddlewareConfig,
)

router = APIRouter(prefix="/api/v1/metrics", tags=["Metrics & Reliability"])


class RuntimeConfigSnapshot(BaseModel):
    """Non-secret runtime model, RAG, memory, and middleware configuration."""

    orbit_env: str
    orbit_llm_provider: str
    orbit_default_model: str
    orbit_fallback_model: str
    orbit_secondary_fallback_model: str | None = None
    orbit_default_temperature: float
    orbit_default_max_tokens: int
    orbit_rag_top_k: int
    orbit_rag_enable_hybrid: bool
    orbit_rag_enable_reranker: bool
    orbit_persistence_backend: str
    middleware: MiddlewareConfig


class RuntimeConfigUpdate(BaseModel):
    """Allowed runtime updates from UI settings panel (secrets are never accepted or exposed)."""

    orbit_default_model: str | None = Field(default=None, min_length=2, max_length=128)
    orbit_fallback_model: str | None = Field(default=None, min_length=2, max_length=128)
    orbit_default_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    orbit_default_max_tokens: int | None = Field(default=None, ge=64, le=16384)
    orbit_rag_top_k: int | None = Field(default=None, ge=1, le=20)
    max_tool_calls_per_run: int | None = Field(default=None, ge=1, le=100)
    execution_timeout_seconds: float | None = Field(default=None, gt=1.0, le=600.0)
    enable_safety_checks: bool | None = None
    enable_summarization: bool | None = None


@router.get("/executions", response_model=list[AgentExecutionMetric])
def list_execution_metrics(
    user_id: str | None = Query(default=None),
    agent_name: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    middleware: MiddlewarePipeline = Depends(get_middleware_pipeline),
) -> list[AgentExecutionMetric]:
    """List recent per-agent execution telemetry entries."""
    return middleware.telemetry.list_metrics(
        user_id=user_id, agent_name=agent_name, limit=limit
    )


@router.get("/summary", response_model=ExecutionMetricsSummary)
def get_execution_metrics_summary(
    user_id: str | None = Query(default=None),
    middleware: MiddlewarePipeline = Depends(get_middleware_pipeline),
) -> ExecutionMetricsSummary:
    """Return aggregated execution, fallback, tool, token, and cost metrics."""
    return middleware.telemetry.summarize(user_id=user_id)


@router.get("/usage-profile")
def get_user_usage_profile(
    user_id: str | None = Query(default=None),
    settings: Settings = Depends(get_app_settings),
    middleware: MiddlewarePipeline = Depends(get_middleware_pipeline),
    token_engine: TokenEngine = Depends(get_token_engine),
) -> dict[str, Any]:
    """Return today's API request count, tokens, cost, and per-model quota limits."""
    return middleware.telemetry.summarize_usage_today(
        user_id=user_id,
        settings=settings,
        token_engine=token_engine,
    )


@router.get("/middleware/config", response_model=MiddlewareConfig)
def get_middleware_configuration(
    middleware: MiddlewarePipeline = Depends(get_middleware_pipeline),
) -> MiddlewareConfig:
    """Inspect active middleware configuration policies."""
    return middleware.config


@router.get("/logs")
def list_recent_server_logs(
    limit: int = Query(default=100, ge=1, le=250),
    level: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    """Return recent secret-redacted ORBIT application logs."""
    return get_recent_logs(limit=limit, level=level)


@router.get("/runtime-config", response_model=RuntimeConfigSnapshot)
def get_runtime_configuration(
    settings: Settings = Depends(get_app_settings),
    middleware: MiddlewarePipeline = Depends(get_middleware_pipeline),
) -> RuntimeConfigSnapshot:
    """Inspect active non-secret model, RAG, persistence, and middleware settings."""
    return RuntimeConfigSnapshot(
        orbit_env=settings.orbit_env,
        orbit_llm_provider=settings.orbit_llm_provider,
        orbit_default_model=settings.orbit_default_model,
        orbit_fallback_model=settings.orbit_fallback_model,
        orbit_secondary_fallback_model=settings.orbit_secondary_fallback_model,
        orbit_default_temperature=settings.orbit_default_temperature,
        orbit_default_max_tokens=settings.orbit_default_max_tokens,
        orbit_rag_top_k=settings.orbit_rag_top_k,
        orbit_rag_enable_hybrid=settings.orbit_rag_enable_hybrid,
        orbit_rag_enable_reranker=settings.orbit_rag_enable_reranker,
        orbit_persistence_backend=settings.orbit_persistence_backend,
        middleware=middleware.config,
    )


@router.patch("/runtime-config", response_model=RuntimeConfigSnapshot)
def update_runtime_configuration(
    patch: RuntimeConfigUpdate,
    settings: Settings = Depends(get_app_settings),
    middleware: MiddlewarePipeline = Depends(get_middleware_pipeline),
) -> RuntimeConfigSnapshot:
    """Safely update non-secret runtime generation, RAG, and middleware settings."""
    if patch.orbit_default_model is not None:
        settings.orbit_default_model = patch.orbit_default_model
    if patch.orbit_fallback_model is not None:
        settings.orbit_fallback_model = patch.orbit_fallback_model
    if patch.orbit_default_temperature is not None:
        settings.orbit_default_temperature = patch.orbit_default_temperature
    if patch.orbit_default_max_tokens is not None:
        settings.orbit_default_max_tokens = patch.orbit_default_max_tokens
    if patch.orbit_rag_top_k is not None:
        settings.orbit_rag_top_k = patch.orbit_rag_top_k

    if patch.max_tool_calls_per_run is not None:
        middleware.config.max_tool_calls_per_run = patch.max_tool_calls_per_run
        settings.orbit_max_tool_calls_per_run = patch.max_tool_calls_per_run
    if patch.execution_timeout_seconds is not None:
        middleware.config.execution_timeout_seconds = patch.execution_timeout_seconds
        settings.orbit_agent_timeout_seconds = patch.execution_timeout_seconds
    if patch.enable_safety_checks is not None:
        middleware.config.enable_safety_checks = patch.enable_safety_checks
        settings.orbit_enable_safety_middleware = patch.enable_safety_checks
    if patch.enable_summarization is not None:
        middleware.config.enable_summarization = patch.enable_summarization
        settings.orbit_enable_summarization_middleware = patch.enable_summarization

    return get_runtime_configuration(settings=settings, middleware=middleware)
