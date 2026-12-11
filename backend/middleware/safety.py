"""Safety and human-approval policy middleware."""

import re

from backend.schemas.agents import AgentResult, ToolExecutionRecord
from backend.schemas.middleware import MiddlewareConfig, SafetyCheckResult

_DESTRUCTIVE_PATTERNS = (
    re.compile(r"\brm\s+-rf\b", re.IGNORECASE),
    re.compile(r"\bdrop\s+table\b", re.IGNORECASE),
    re.compile(r"\bformat\s+c:", re.IGNORECASE),
)

_APPROVAL_REQUIRED_TOOLS = frozenset({"draft_email", "request_external_approval"})


class SafetyApprovalMiddleware:
    """Enforces safety blocklists and mandatory human-approval checks."""

    def __init__(self, config: MiddlewareConfig) -> None:
        self._config = config

    def check_input(self, text: str) -> SafetyCheckResult:
        """Scan incoming user instructions for unsafe destructive commands or approval hints."""
        if not self._config.enable_safety_checks:
            return SafetyCheckResult(allowed=True)

        for pattern in _DESTRUCTIVE_PATTERNS:
            if pattern.search(text):
                return SafetyCheckResult(
                    allowed=False,
                    requires_approval=True,
                    flagged_reasons=[
                        f"Blocked potentially destructive command pattern: '{pattern.pattern}'"
                    ],
                )

        lowered = text.lower()
        approval_markers = ("send email", "book ", "transfer ", "delete all", "publish ")
        reasons = [
            f"Sensitive action keyword detected: '{marker.strip()}'"
            for marker in approval_markers
            if marker in lowered
        ]
        return SafetyCheckResult(
            allowed=True,
            requires_approval=bool(reasons),
            flagged_reasons=reasons,
        )

    def enforce_post_execution(
        self,
        result: AgentResult,
        tool_executions: list[ToolExecutionRecord],
    ) -> AgentResult:
        """Ensure approval-gated tools always yield requires_approval=True."""
        if not self._config.enable_safety_checks:
            return result

        triggered = any(
            rec.tool_name in _APPROVAL_REQUIRED_TOOLS and rec.status == "success"
            for rec in tool_executions
        )
        if triggered and (not result.requires_approval or result.status == "completed"):
            return result.model_copy(
                update={
                    "requires_approval": True,
                    "status": "awaiting_approval",
                    "next_action": result.next_action
                    or "Human approval required before external execution.",
                }
            )
        return result
