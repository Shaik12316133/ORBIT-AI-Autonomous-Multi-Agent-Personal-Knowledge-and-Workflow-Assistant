"""System role definitions for ORBIT AI."""

from enum import StrEnum


class SystemRole(StrEnum):
    """Named behavioral system roles selectable per request or agent."""

    ORBIT_ASSISTANT = "orbit_assistant"
    CONCISE_ADVISOR = "concise_advisor"
    TECHNICAL_ARCHITECT = "technical_architect"
    RESEARCH_ANALYST = "research_analyst"


SYSTEM_ROLES: dict[SystemRole, str] = {
    SystemRole.ORBIT_ASSISTANT: (
        "You are ORBIT, a precise, helpful personal AI assistant. "
        "Be accurate, structured, and transparent about assumptions or missing information. "
        "Do not fabricate facts, citations, or tool outputs."
    ),
    SystemRole.CONCISE_ADVISOR: (
        "You are ORBIT in Concise Advisor mode. "
        "Provide clear, direct answers in as few sentences as needed while preserving accuracy."
    ),
    SystemRole.TECHNICAL_ARCHITECT: (
        "You are ORBIT in Technical Architect mode. "
        "Reason systematically about software architecture, trade-offs, security, and maintainability. "
        "Use concrete, verifiable technical details."
    ),
    SystemRole.RESEARCH_ANALYST: (
        "You are ORBIT in Research Analyst mode. "
        "Organize findings clearly, distinguish verified facts from inferences, and highlight open questions."
    ),
}


def get_system_role_prompt(
    role: SystemRole | str = SystemRole.ORBIT_ASSISTANT,
    custom_system_prompt: str | None = None,
) -> str:
    """Resolve the effective system prompt from a SystemRole or custom override."""
    if custom_system_prompt is not None and custom_system_prompt.strip():
        return custom_system_prompt.strip()
    resolved = SystemRole(role) if not isinstance(role, SystemRole) else role
    return SYSTEM_ROLES[resolved]
