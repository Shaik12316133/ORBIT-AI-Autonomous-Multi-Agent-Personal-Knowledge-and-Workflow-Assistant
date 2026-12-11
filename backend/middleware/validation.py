"""Request validation middleware sanitizing and verifying user inputs before execution."""

import re

from backend.core.exceptions import RequestValidationError
from backend.schemas.middleware import MiddlewareConfig

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_USER_ID_RE = re.compile(r"^[A-Za-z0-9_.:@\-]{1,128}$")


class RequestValidationMiddleware:
    """Validates user identifiers, input size limits, and control character hygiene."""

    def __init__(self, config: MiddlewareConfig) -> None:
        self._config = config

    def validate_and_sanitize(
        self,
        *,
        user_id: str,
        text: str,
    ) -> tuple[str, str]:
        """Validate user_id and sanitize text; raises RequestValidationError on violations."""
        uid = user_id.strip()
        if not _USER_ID_RE.match(uid):
            raise RequestValidationError(
                "Invalid user_id format; must be 1-128 safe identifier characters."
            )

        cleaned = _CONTROL_CHARS_RE.sub("", text).strip()
        if not cleaned:
            raise RequestValidationError("Request instruction/message cannot be empty.")

        if len(cleaned) > self._config.max_input_chars:
            raise RequestValidationError(
                f"Input length ({len(cleaned)}) exceeds maximum allowed ({self._config.max_input_chars} chars)."
            )

        return uid, cleaned
