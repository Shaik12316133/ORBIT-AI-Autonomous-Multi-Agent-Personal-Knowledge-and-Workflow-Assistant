"""Tests for system roles and PromptRegistry validation."""

import pytest

from backend.core.exceptions import PromptTemplateError
from backend.prompts.roles import SystemRole, get_system_role_prompt
from backend.prompts.templates import PromptRegistry


def test_prompt_registry_formats_defaults_cleanly() -> None:
    registry = PromptRegistry()
    rendered = registry.format_text(
        "task_summary",
        user_name="Rohith",
        topic="RAG Architecture",
        priority="high",
    )
    assert "Rohith" in rendered
    assert "RAG Architecture" in rendered
    assert "high" in rendered


def test_prompt_registry_catches_variable_mismatch() -> None:
    registry = PromptRegistry()
    # Regression guard for legacy prompt_template.py typo ('uesr_name' vs 'user_name')
    with pytest.raises(PromptTemplateError):
        registry.register_text_template(
            name="broken_template",
            template="Dear {user_name}, welcome to {brand_name}.",
            input_variables=["uesr_name", "brand_name"],
        )


def test_prompt_registry_catches_missing_format_variable() -> None:
    registry = PromptRegistry()
    with pytest.raises(PromptTemplateError):
        registry.format_text("task_summary", user_name="Rohith")


def test_build_chat_prompt_formats_messages() -> None:
    prompt = PromptRegistry.build_chat_prompt(include_history=True)
    prompt_value = prompt.format_prompt(
        system_prompt="You are ORBIT.",
        history=[],
        user_input="Hello!",
    )
    messages = prompt_value.to_messages()
    assert len(messages) == 2
    assert messages[0].content == "You are ORBIT."
    assert messages[1].content == "Hello!"


def test_system_role_resolution_and_override() -> None:
    default_prompt = get_system_role_prompt(SystemRole.CONCISE_ADVISOR)
    assert "Concise Advisor" in default_prompt

    custom = get_system_role_prompt(
        SystemRole.ORBIT_ASSISTANT, custom_system_prompt="Custom instruction."
    )
    assert custom == "Custom instruction."
