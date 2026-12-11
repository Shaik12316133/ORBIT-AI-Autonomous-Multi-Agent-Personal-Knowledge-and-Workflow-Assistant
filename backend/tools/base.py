"""Common validated tool interface with retry logic and execution tracking."""

import json
import time
from collections.abc import Callable
from threading import RLock
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from backend.core.exceptions import ToolExecutionLimitError
from backend.core.logging import get_logger
from backend.schemas.agents import ToolExecutionRecord

logger = get_logger("tools_base")


class ToolExecutionTracker:
    """Thread-safe collector of ToolExecutionRecord entries with optional call cap."""

    def __init__(self, *, max_calls: int | None = None) -> None:
        self._lock = RLock()
        self._max_calls = max_calls
        self._records: list[ToolExecutionRecord] = []

    def check_limit(self, tool_name: str) -> None:
        """Enforce max_calls per run if configured."""
        if self._max_calls is None:
            return
        with self._lock:
            if len(self._records) >= self._max_calls:
                raise ToolExecutionLimitError(tool_name, self._max_calls)

    def record(self, entry: ToolExecutionRecord) -> None:
        with self._lock:
            self._records.append(entry)

    def entries(self) -> list[ToolExecutionRecord]:
        with self._lock:
            return list(self._records)


def _sanitize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Truncate overly long values and strip sensitive keys before logging/tracking."""
    sensitive = ("api_key", "token", "secret", "password", "dsn")
    cleaned: dict[str, Any] = {}
    for k, v in args.items():
        if any(s in k.lower() for s in sensitive):
            cleaned[k] = "***REDACTED***"
        elif isinstance(v, str) and len(v) > 240:
            cleaned[k] = v[:240] + "..."
        else:
            cleaned[k] = v
    return cleaned


def build_validated_tool(
    *,
    name: str,
    description: str,
    args_schema: type[BaseModel],
    func: Callable[..., Any],
    tracker: ToolExecutionTracker | None = None,
    max_retries: int = 1,
    retry_delay_seconds: float = 0.25,
) -> StructuredTool:
    """Wrap a Python callable in a Pydantic-validated, tracked, retry-safe StructuredTool."""

    def _wrapped(**kwargs: Any) -> str:
        if tracker is not None:
            tracker.check_limit(name)
        validated = args_schema(**kwargs)
        payload = validated.model_dump()
        start = time.perf_counter()
        last_error: str | None = None
        attempts = 0

        for attempt in range(1, max_retries + 2):
            attempts = attempt
            try:
                result = func(**payload)
                duration_ms = round((time.perf_counter() - start) * 1000, 2)
                serialized = (
                    result
                    if isinstance(result, str)
                    else json.dumps(result, default=str, ensure_ascii=False)
                )
                if tracker is not None:
                    tracker.record(
                        ToolExecutionRecord(
                            tool_name=name,
                            arguments=_sanitize_args(payload),
                            status="success",
                            attempts=attempts,
                            duration_ms=duration_ms,
                            output_preview=serialized[:300],
                        )
                    )
                return serialized
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Tool '%s' failed attempt %d/%d: %s",
                    name,
                    attempt,
                    max_retries + 1,
                    last_error,
                )
                if attempt <= max_retries and retry_delay_seconds > 0:
                    time.sleep(retry_delay_seconds)

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        if tracker is not None:
            tracker.record(
                ToolExecutionRecord(
                    tool_name=name,
                    arguments=_sanitize_args(payload),
                    status="failed",
                    attempts=attempts,
                    duration_ms=duration_ms,
                    error=last_error,
                )
            )
        return json.dumps({"ok": False, "tool": name, "error": last_error})

    return StructuredTool.from_function(
        func=_wrapped,
        name=name,
        description=description,
        args_schema=args_schema,
        handle_tool_error=True,
    )
