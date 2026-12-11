"""Prompt management modules for ORBIT AI."""

from backend.prompts.roles import SYSTEM_ROLES, SystemRole, get_system_role_prompt
from backend.prompts.templates import PromptRegistry

__all__ = [
    "SystemRole",
    "SYSTEM_ROLES",
    "get_system_role_prompt",
    "PromptRegistry",
]
