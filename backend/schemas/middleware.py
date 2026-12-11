"""Pydantic schemas for middleware configuration, execution metrics, and safety checks."""

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class MiddlewareConfig(BaseModel):
    """Declarative configuration controlling all ORBIT middleware policies."""

    enable_validation: bool = True
    enable_safety_checks: bool = True
    enable_summarization: bool = True
    max_input_chars: int = Field(default=16000, ge=64, le=100000)
    max_tool_calls_per_run: int = Field(default=10, ge=1, le=100)
    execution_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    request_token_budget: int = Field(default=16000, ge=256, le=200000)
    retry_max_attempts: int = Field(default=2, ge=1, le=5)
    retry_base_delay_seconds: float = Field(default=0.3, ge=0.0, le=10.0)
    summarization_trigger_tokens: int = Field(default=3000, ge=100, le=100000)
    summarization_keep_messages: int = Field(default=6, ge=1, le=100)


class SafetyCheckResult(BaseModel):
    """Result emitted by SafetyApprovalMiddleware."""

    allowed: bool = True
    requires_approval: bool = False
    flagged_reasons: list[str] = Field(default_factory=list)


class AgentExecutionMetric(BaseModel):
    """Per-agent execution telemetry record."""

    execution_id: str = Field(default_factory=lambda: f"exec_{uuid4().hex[:12]}")
    agent_name: str
    user_id: str
    status: Literal["completed", "awaiting_approval", "needs_clarification", "failed", "timed_out"]
    model_used: str = ""
    fallback_used: bool = False
    duration_ms: float = 0.0
    tool_calls: int = 0
    failed_tool_calls: int = 0
    estimated_tokens: int = 0
    estimated_cost_usd: float = 0.0
    requires_approval: bool = False
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ExecutionMetricsSummary(BaseModel):
    """Aggregated telemetry summary across recorded agent/workflow executions."""

    total_executions: int = 0
    succeeded: int = 0
    awaiting_approval: int = 0
    failed: int = 0
    fallback_count: int = 0
    total_tool_calls: int = 0
    total_estimated_tokens: int = 0
    total_estimated_cost_usd: float = 0.0
    avg_duration_ms: float = 0.0
    by_agent: dict[str, int] = Field(default_factory=dict)
