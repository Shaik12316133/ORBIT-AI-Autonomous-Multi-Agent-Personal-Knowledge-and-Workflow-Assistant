"""Composable, configurable MiddlewarePipeline decoupled from individual agents."""

import time
from collections.abc import Callable

from backend.core.config import Settings, get_settings
from backend.core.exceptions import (
    ExecutionTimeoutError,
    OrbitError,
    RequestValidationError,
    TokenBudgetExceededError,
    ToolExecutionLimitError,
)
from backend.core.llm_factory import LLMFactory
from backend.core.logging import get_logger
from backend.core.token_tracker import TokenEngine
from backend.middleware.budgets import TokenBudgetMiddleware
from backend.middleware.model_fallback import ModelFallbackMiddleware
from backend.middleware.retry import RetryPolicyMiddleware
from backend.middleware.safety import SafetyApprovalMiddleware
from backend.middleware.summarization import SummarizationMiddlewareAdapter
from backend.middleware.telemetry import ExecutionTelemetryStore
from backend.middleware.timeouts import ExecutionTimeoutMiddleware
from backend.middleware.validation import RequestValidationMiddleware
from backend.schemas.agents import AgentResult, AgentRunRequest
from backend.schemas.middleware import AgentExecutionMetric, MiddlewareConfig

logger = get_logger("middleware.pipeline")


class MiddlewarePipeline:
    """Coordinates validation, safety, budgets, timeouts, retries, and telemetry."""

    def __init__(
        self,
        *,
        config: MiddlewareConfig | None = None,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
        token_engine: TokenEngine | None = None,
        telemetry: ExecutionTelemetryStore | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._config = config or self._config_from_settings(self._settings)
        self._token_engine = token_engine or TokenEngine()
        self._llm_factory = llm_factory or LLMFactory(self._settings)

        self.validation = RequestValidationMiddleware(self._config)
        self.safety = SafetyApprovalMiddleware(self._config)
        self.budgets = TokenBudgetMiddleware(
            self._config, token_engine=self._token_engine
        )
        self.timeouts = ExecutionTimeoutMiddleware(self._config)
        self.retry = RetryPolicyMiddleware(self._config)
        self.summarization = SummarizationMiddlewareAdapter(
            self._config,
            llm_factory=self._llm_factory,
            token_engine=self._token_engine,
            settings=self._settings,
        )
        self.model_fallback = ModelFallbackMiddleware(
            llm_factory=self._llm_factory, settings=self._settings
        )
        self.telemetry = telemetry or ExecutionTelemetryStore()

    @property
    def config(self) -> MiddlewareConfig:
        return self._config

    def record_llm_call(
        self,
        *,
        agent_name: str,
        user_id: str,
        ai_message: object,
        model_used: str,
        fallback_used: bool = False,
        duration_ms: float = 0.0,
        prompt_fallback_text: str = "",
    ) -> None:
        """Record token usage, cost, and latency for non-agent LLM calls (direct chat / synthesis)."""
        usage_meta = getattr(ai_message, "usage_metadata", None)
        resp_meta = getattr(ai_message, "response_metadata", None) or {}
        tok_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        in_tok = 0
        out_tok = 0
        if isinstance(usage_meta, dict):
            in_tok = int(usage_meta.get("input_tokens", 0) or 0)
            out_tok = int(usage_meta.get("output_tokens", 0) or 0)
        elif isinstance(tok_usage, dict):
            in_tok = int(tok_usage.get("prompt_tokens", tok_usage.get("input_tokens", 0)) or 0)
            out_tok = int(tok_usage.get("completion_tokens", tok_usage.get("output_tokens", 0)) or 0)

        content = getattr(ai_message, "content", "")
        out_text = content if isinstance(content, str) else str(content)
        if in_tok + out_tok == 0:
            in_tok = self._token_engine.count_text_tokens(prompt_fallback_text, model_used)
            out_tok = self._token_engine.count_text_tokens(out_text, model_used)

        total_tok = in_tok + out_tok
        est_cost = self._token_engine.estimate_cost(model_used, in_tok, out_tok)
        self.budgets.record_tokens(user_id, total_tok)
        self.telemetry.record(
            AgentExecutionMetric(
                agent_name=agent_name,
                user_id=user_id,
                status="completed",
                model_used=model_used,
                fallback_used=fallback_used,
                duration_ms=round(duration_ms, 2),
                tool_calls=0,
                failed_tool_calls=0,
                estimated_tokens=total_tok,
                estimated_cost_usd=est_cost,
                requires_approval=False,
                metadata={"direct_llm": True},
            )
        )

    @staticmethod
    def _config_from_settings(settings: Settings) -> MiddlewareConfig:
        return MiddlewareConfig(
            enable_validation=True,
            enable_safety_checks=settings.orbit_enable_safety_middleware,
            enable_summarization=settings.orbit_enable_summarization_middleware,
            max_tool_calls_per_run=settings.orbit_max_tool_calls_per_run,
            execution_timeout_seconds=settings.orbit_agent_timeout_seconds,
            request_token_budget=settings.orbit_request_token_budget,
            retry_max_attempts=settings.orbit_retry_max_attempts,
            retry_base_delay_seconds=settings.orbit_retry_base_delay_seconds,
            summarization_trigger_tokens=settings.orbit_summarization_trigger_tokens,
            summarization_keep_messages=settings.orbit_summarization_keep_messages,
        )

    def execute_agent(
        self,
        *,
        agent_name: str,
        request: AgentRunRequest,
        runner: Callable[[AgentRunRequest], AgentResult],
    ) -> AgentResult:
        """Run a specialist agent through the full middleware stack."""
        start = time.perf_counter()
        sanitized_request = request

        try:
            if self._config.enable_validation:
                uid, cleaned_instr = self.validation.validate_and_sanitize(
                    user_id=request.user_id,
                    text=request.instruction,
                )
                sanitized_request = request.model_copy(
                    update={"user_id": uid, "instruction": cleaned_instr}
                )

            safety_check = self.safety.check_input(sanitized_request.instruction)
            if not safety_check.allowed:
                raise RequestValidationError(
                    "; ".join(safety_check.flagged_reasons) or "Blocked by safety policy."
                )

            in_tokens = self.budgets.check_request_budget(
                text=sanitized_request.instruction,
                model_name=self._settings.orbit_default_model,
            )

            def _guarded_attempt() -> AgentResult:
                return self.timeouts.run_with_timeout(
                    agent_name,
                    lambda: runner(sanitized_request),
                )

            result, attempts = self.retry.execute(agent_name, _guarded_attempt)
            result = self.safety.enforce_post_execution(result, result.tool_executions)
            if safety_check.requires_approval and not result.requires_approval:
                result = result.model_copy(
                    update={
                        "requires_approval": True,
                        "status": "awaiting_approval",
                        "next_action": result.next_action
                        or "Human approval required by safety middleware.",
                    }
                )

            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            active_model = result.model_used or self._settings.orbit_default_model
            meta = result.metadata or {}
            actual_in = int(meta.get("actual_input_tokens", 0) or 0)
            actual_out = int(meta.get("actual_output_tokens", 0) or 0)
            if actual_in + actual_out > 0:
                eff_in = actual_in
                eff_out = actual_out
            else:
                tool_toks = sum(
                    self._token_engine.count_text_tokens(t.output_preview, active_model)
                    for t in result.tool_executions
                )
                eff_in = in_tokens + tool_toks
                eff_out = self._token_engine.count_text_tokens(
                    result.summary + "\n" + "\n".join(result.findings),
                    active_model,
                )
            total_est = eff_in + eff_out
            est_cost = self._token_engine.estimate_cost(
                active_model,
                eff_in,
                eff_out,
            )
            self.budgets.record_tokens(sanitized_request.user_id, total_est)

            self.telemetry.record(
                AgentExecutionMetric(
                    agent_name=agent_name,
                    user_id=sanitized_request.user_id,
                    status=result.status,
                    model_used=result.model_used,
                    fallback_used=result.fallback_used,
                    duration_ms=duration_ms,
                    tool_calls=len(result.tool_executions),
                    failed_tool_calls=sum(
                        1 for t in result.tool_executions if t.status == "failed"
                    ),
                    estimated_tokens=total_est,
                    estimated_cost_usd=est_cost,
                    requires_approval=result.requires_approval,
                    metadata={"attempts": attempts},
                )
            )
            return result

        except (
            RequestValidationError,
            TokenBudgetExceededError,
            ToolExecutionLimitError,
        ) as exc:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            self.telemetry.record(
                AgentExecutionMetric(
                    agent_name=agent_name,
                    user_id=request.user_id,
                    status="failed",
                    duration_ms=duration_ms,
                    error=exc.message,
                )
            )
            raise
        except ExecutionTimeoutError as exc:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            self.telemetry.record(
                AgentExecutionMetric(
                    agent_name=agent_name,
                    user_id=request.user_id,
                    status="timed_out",
                    duration_ms=duration_ms,
                    error=exc.message,
                )
            )
            return AgentResult(
                agent_name=agent_name,
                status="failed",
                summary=exc.message,
                metadata={"timed_out": True},
            )
        except OrbitError as exc:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            self.telemetry.record(
                AgentExecutionMetric(
                    agent_name=agent_name,
                    user_id=request.user_id,
                    status="failed",
                    duration_ms=duration_ms,
                    error=exc.message,
                )
            )
            return AgentResult(
                agent_name=agent_name,
                status="failed",
                summary=exc.message,
            )
        except Exception as exc:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.exception("Unhandled middleware exception for agent=%s", agent_name)
            self.telemetry.record(
                AgentExecutionMetric(
                    agent_name=agent_name,
                    user_id=request.user_id,
                    status="failed",
                    duration_ms=duration_ms,
                    error=str(exc),
                )
            )
            return AgentResult(
                agent_name=agent_name,
                status="failed",
                summary=f"Agent execution error: {exc}",
            )
