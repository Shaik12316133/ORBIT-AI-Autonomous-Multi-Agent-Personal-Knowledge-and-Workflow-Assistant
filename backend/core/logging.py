"""Structured, secret-safe logging configuration for ORBIT AI."""

import logging
import re
import sys
from collections import deque
from collections.abc import Iterable
from datetime import UTC, datetime
from threading import RLock
from typing import Any

_SECRET_URL_PATTERN = re.compile(r"(postgresql(?:\+\w+)?://[^:\s]+:)([^@\s]+)(@)")
_BEARER_PATTERN = re.compile(r"(Bearer\s+)([A-Za-z0-9._\-]+)", re.IGNORECASE)


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts known secrets and credential patterns."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if len(s) >= 6]

    def update_secrets(self, secrets: Iterable[str]) -> None:
        """Replace tracked secret literals with an updated collection."""
        self._secrets = [s for s in secrets if len(s) >= 6]

    def redact(self, text: str) -> str:
        """Mask known secret values and credential patterns inside a string."""
        cleaned = _SECRET_URL_PATTERN.sub(r"\1***REDACTED***\3", text)
        cleaned = _BEARER_PATTERN.sub(r"\1***REDACTED***", cleaned)
        for secret in self._secrets:
            if secret in cleaned:
                cleaned = cleaned.replace(secret, "***REDACTED***")
        return cleaned

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize record message and arguments before formatting."""
        if isinstance(record.msg, str):
            record.msg = self.redact(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self.redact(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: (self.redact(v) if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
        return True


_REDACTING_FILTER = SecretRedactingFilter()


class _RecentLogBufferHandler(logging.Handler):
    """Thread-safe ring buffer capturing recent secret-redacted log entries for API inspection."""

    def __init__(self, maxlen: int = 250) -> None:
        super().__init__()
        self._lock = RLock()
        self._records: deque[dict[str, Any]] = deque(maxlen=maxlen)

    def emit(self, record: logging.LogRecord) -> None:
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": _REDACTING_FILTER.redact(record.getMessage()),
        }
        with self._lock:
            self._records.appendleft(entry)

    def list_recent(
        self, *, limit: int = 100, level: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._records)
        if level:
            target = level.strip().upper()
            items = [i for i in items if i["level"] == target]
        return items[:limit]


_LOG_BUFFER_HANDLER = _RecentLogBufferHandler()
_LOG_BUFFER_HANDLER.addFilter(_REDACTING_FILTER)


def configure_logging(
    level: str = "INFO",
    secrets: Iterable[str] = (),
) -> logging.Logger:
    """Configure root ORBIT logger with consistent formatting and secret redaction."""
    _REDACTING_FILTER.update_secrets(secrets)

    orbit_logger = logging.getLogger("orbit")
    orbit_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    orbit_logger.propagate = False

    if not orbit_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(_REDACTING_FILTER)
        orbit_logger.addHandler(handler)

    if _LOG_BUFFER_HANDLER not in orbit_logger.handlers:
        orbit_logger.addHandler(_LOG_BUFFER_HANDLER)

    return orbit_logger


def get_recent_logs(
    *, limit: int = 100, level: str | None = None
) -> list[dict[str, Any]]:
    """Return recent secret-redacted ORBIT log entries."""
    orbit_logger = logging.getLogger("orbit")
    if _LOG_BUFFER_HANDLER not in orbit_logger.handlers:
        orbit_logger.addHandler(_LOG_BUFFER_HANDLER)
    return _LOG_BUFFER_HANDLER.list_recent(limit=limit, level=level)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the 'orbit' namespace."""
    if name.startswith("orbit"):
        return logging.getLogger(name)
    return logging.getLogger(f"orbit.{name}")
