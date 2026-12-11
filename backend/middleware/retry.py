"""Configurable exponential-backoff retry policy middleware."""

import time
from collections.abc import Callable
from typing import TypeVar

from backend.core.exceptions import (
    ExecutionTimeoutError,
    RequestValidationError,
    TokenBudgetExceededError,
    ToolExecutionLimitError,
)
from backend.core.logging import get_logger
from backend.schemas.middleware import MiddlewareConfig

logger = get_logger("middleware.retry")

T = TypeVar("T")

_NON_RETRIABLE_TYPES = (
    RequestValidationError,
    TokenBudgetExceededError,
    ToolExecutionLimitError,
    ExecutionTimeoutError,
    ValueError,
    TypeError,
)


class RetryPolicyMiddleware:
    """Executes operations with configurable transient-failure retries and backoff."""

    def __init__(self, config: MiddlewareConfig) -> None:
        self._config = config

    def execute(
        self,
        operation_name: str,
        fn: Callable[[], T],
        *,
        max_attempts: int | None = None,
    ) -> tuple[T, int]:
        """Run `fn()` up to `max_attempts`, returning `(result, attempts_used)`."""
        attempts_allowed = max(
            1,
            max_attempts if max_attempts is not None else self._config.retry_max_attempts,
        )
        base_delay = self._config.retry_base_delay_seconds

        last_exc: Exception | None = None
        for attempt in range(1, attempts_allowed + 1):
            try:
                return fn(), attempt
            except _NON_RETRIABLE_TYPES:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt >= attempts_allowed:
                    break
                delay = base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "Transient failure in '%s' (attempt %d/%d): %s; retrying in %.2fs",
                    operation_name,
                    attempt,
                    attempts_allowed,
                    exc,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)

        assert last_exc is not None
        raise last_exc
