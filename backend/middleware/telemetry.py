"""Thread-safe execution telemetry store (PostgreSQL-persistent + in-memory) and metrics aggregation."""

import json
from datetime import datetime
from threading import RLock
from typing import TYPE_CHECKING, Any

from backend.core.logging import get_logger
from backend.schemas.middleware import AgentExecutionMetric, ExecutionMetricsSummary

if TYPE_CHECKING:
    from backend.core.config import Settings
    from backend.core.token_tracker import TokenEngine
    from backend.database.postgres import PostgresDatabaseManager

logger = get_logger("middleware.telemetry")


class ExecutionTelemetryStore:
    """Records per-agent and per-workflow telemetry in PostgreSQL (when available) or memory."""

    def __init__(
        self,
        *,
        db_manager: "PostgresDatabaseManager | None" = None,
        max_entries: int = 1000,
    ) -> None:
        self._lock = RLock()
        self._db = db_manager
        self._max_entries = max_entries
        self._entries: list[AgentExecutionMetric] = []
        if self._db is not None:
            self._db.ensure_schema()

    def record(self, metric: AgentExecutionMetric) -> AgentExecutionMetric:
        """Persist metric to PostgreSQL/memory and emit a structured telemetry log entry."""
        if self._db is not None:
            try:
                pool = self._db.get_pool()
                with pool.connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO orbit_execution_metrics (
                            execution_id, agent_name, user_id, status, model_used, fallback_used,
                            duration_ms, tool_calls, failed_tool_calls, estimated_tokens,
                            estimated_cost_usd, requires_approval, error, metadata, timestamp
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                        ON CONFLICT (execution_id) DO NOTHING
                        """,
                        (
                            metric.execution_id,
                            metric.agent_name,
                            metric.user_id,
                            metric.status,
                            metric.model_used,
                            metric.fallback_used,
                            metric.duration_ms,
                            metric.tool_calls,
                            metric.failed_tool_calls,
                            metric.estimated_tokens,
                            metric.estimated_cost_usd,
                            metric.requires_approval,
                            metric.error,
                            json.dumps(metric.metadata),
                            metric.timestamp,
                        ),
                    )
            except Exception as exc:
                logger.warning("Failed to persist telemetry to PostgreSQL: %s", exc)

        with self._lock:
            self._entries.append(metric)
            if len(self._entries) > self._max_entries:
                self._entries = self._entries[-self._max_entries :]

        logger.info(
            "Execution metric agent=%s user_id=%s status=%s model=%s fallback=%s duration_ms=%.2f tools=%d tokens=%d",
            metric.agent_name,
            metric.user_id,
            metric.status,
            metric.model_used,
            metric.fallback_used,
            metric.duration_ms,
            metric.tool_calls,
            metric.estimated_tokens,
        )
        return metric

    def list_metrics(
        self,
        *,
        user_id: str | None = None,
        agent_name: str | None = None,
        limit: int = 100,
    ) -> list[AgentExecutionMetric]:
        """Return recent execution metrics optionally filtered by user_id and agent_name."""
        if self._db is not None:
            try:
                clauses: list[str] = []
                params: list[Any] = []
                if user_id:
                    clauses.append("user_id = %s")
                    params.append(user_id)
                if agent_name:
                    clauses.append("agent_name = %s")
                    params.append(agent_name)
                where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
                params.append(limit)
                pool = self._db.get_pool()
                with pool.connection() as conn:
                    rows = conn.execute(
                        f"""
                        SELECT execution_id, agent_name, user_id, status, model_used, fallback_used,
                               duration_ms, tool_calls, failed_tool_calls, estimated_tokens,
                               estimated_cost_usd, requires_approval, error, metadata, timestamp
                        FROM orbit_execution_metrics
                        {where_sql}
                        ORDER BY timestamp DESC
                        LIMIT %s
                        """,
                        tuple(params),
                    ).fetchall()
                return [
                    AgentExecutionMetric(
                        execution_id=r[0],
                        agent_name=r[1],
                        user_id=r[2],
                        status=r[3],
                        model_used=r[4],
                        fallback_used=bool(r[5]),
                        duration_ms=float(r[6]),
                        tool_calls=int(r[7]),
                        failed_tool_calls=int(r[8]),
                        estimated_tokens=int(r[9]),
                        estimated_cost_usd=float(r[10]),
                        requires_approval=bool(r[11]),
                        error=r[12],
                        metadata=dict(r[13] or {}),
                        timestamp=r[14],
                    )
                    for r in rows
                ]
            except Exception as exc:
                logger.warning("Falling back to in-memory telemetry query: %s", exc)

        with self._lock:
            items = list(self._entries)
        if user_id:
            items = [m for m in items if m.user_id == user_id]
        if agent_name:
            items = [m for m in items if m.agent_name == agent_name]
        return list(reversed(items[-limit:]))

    def summarize(self, *, user_id: str | None = None) -> ExecutionMetricsSummary:
        """Compute aggregated execution statistics."""
        items = self.list_metrics(user_id=user_id, limit=self._max_entries)
        if not items:
            return ExecutionMetricsSummary()

        by_agent: dict[str, int] = {}
        total_duration = 0.0
        succeeded = 0
        awaiting = 0
        failed = 0
        fallbacks = 0
        total_tools = 0
        total_tokens = 0
        total_cost = 0.0

        for m in items:
            by_agent[m.agent_name] = by_agent.get(m.agent_name, 0) + 1
            total_duration += m.duration_ms
            if m.status == "completed":
                succeeded += 1
            elif m.status == "awaiting_approval":
                awaiting += 1
            elif m.status in {"failed", "timed_out"}:
                failed += 1
            if m.fallback_used:
                fallbacks += 1
            total_tools += m.tool_calls
            total_tokens += m.estimated_tokens
            total_cost += m.estimated_cost_usd

        return ExecutionMetricsSummary(
            total_executions=len(items),
            succeeded=succeeded,
            awaiting_approval=awaiting,
            failed=failed,
            fallback_count=fallbacks,
            total_tool_calls=total_tools,
            total_estimated_tokens=total_tokens,
            total_estimated_cost_usd=round(total_cost, 6),
            avg_duration_ms=round(total_duration / len(items), 2),
            by_agent=by_agent,
        )

    def summarize_usage_today(
        self,
        *,
        user_id: str | None = None,
        settings: "Settings",
        token_engine: "TokenEngine",
    ) -> dict[str, Any]:
        """Compute today's requests, tokens, estimated cost, and per-model quota usage."""
        today_local = datetime.now().astimezone().date()
        all_items = self.list_metrics(user_id=user_id, limit=self._max_entries)
        today_items = [
            m for m in all_items if m.timestamp.astimezone().date() == today_local
        ]

        configured_models: list[str] = []
        for candidate in (
            settings.orbit_default_model,
            settings.orbit_fallback_model,
            settings.orbit_secondary_fallback_model,
        ):
            if candidate and candidate not in configured_models:
                configured_models.append(candidate)

        by_model: dict[str, dict[str, Any]] = {}
        for model_id in configured_models:
            prof = token_engine.get_model_profile(model_id)
            by_model[model_id] = {
                "model": model_id,
                "requests_today": 0,
                "tokens_today": 0,
                "estimated_cost_usd": 0.0,
                "daily_token_limit": prof.daily_token_limit,
                "tpm_limit": prof.tpm_limit,
                "daily_request_limit": prof.daily_request_limit,
                "remaining_tokens_today": prof.daily_token_limit,
            }

        total_tokens = 0
        total_cost = 0.0
        for item in today_items:
            model_id = item.model_used or settings.orbit_default_model
            if model_id not in by_model:
                prof = token_engine.get_model_profile(model_id)
                by_model[model_id] = {
                    "model": model_id,
                    "requests_today": 0,
                    "tokens_today": 0,
                    "estimated_cost_usd": 0.0,
                    "daily_token_limit": prof.daily_token_limit,
                    "tpm_limit": prof.tpm_limit,
                    "daily_request_limit": prof.daily_request_limit,
                    "remaining_tokens_today": prof.daily_token_limit,
                }
            bucket = by_model[model_id]
            bucket["requests_today"] += 1
            bucket["tokens_today"] += item.estimated_tokens
            bucket["estimated_cost_usd"] = round(
                bucket["estimated_cost_usd"] + item.estimated_cost_usd, 6
            )
            if bucket["daily_token_limit"] is not None:
                bucket["remaining_tokens_today"] = max(
                    0, bucket["daily_token_limit"] - bucket["tokens_today"]
                )
            total_tokens += item.estimated_tokens
            total_cost += item.estimated_cost_usd

        return {
            "user_id": user_id or "default_user",
            "date": today_local.isoformat(),
            "provider": settings.orbit_llm_provider,
            "default_model": settings.orbit_default_model,
            "requests_today": len(today_items),
            "tokens_today": total_tokens,
            "estimated_cost_today_usd": round(total_cost, 6),
            "models": list(by_model.values()),
        }
