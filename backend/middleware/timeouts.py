"""Execution timeout middleware bounding synchronous agent/workflow calls."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import TypeVar

from backend.core.exceptions import ExecutionTimeoutError
from backend.schemas.middleware import MiddlewareConfig

T = TypeVar("T")


class ExecutionTimeoutMiddleware:
    """Runs synchronous callables under a strict wall-clock timeout."""

    def __init__(self, config: MiddlewareConfig) -> None:
        self._config = config

    def run_with_timeout(
        self,
        target_name: str,
        fn: Callable[[], T],
        *,
        timeout_seconds: float | None = None,
    ) -> T:
        """Execute `fn()` and raise ExecutionTimeoutError if it exceeds timeout."""
        limit = (
            timeout_seconds
            if timeout_seconds is not None
            else self._config.execution_timeout_seconds
        )
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(fn)
        try:
            return future.result(timeout=limit)
        except FuturesTimeoutError as exc:
            future.cancel()
            raise ExecutionTimeoutError(target_name, limit) from exc
        finally:
            # Don't block waiting on a hung worker thread after timeout
            executor.shutdown(wait=False, cancel_futures=True)
