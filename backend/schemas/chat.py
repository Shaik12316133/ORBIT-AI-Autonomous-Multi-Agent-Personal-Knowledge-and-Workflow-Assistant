"""Pydantic request and response schemas for core chat and health endpoints."""

from typing import Literal

from pydantic import BaseModel, Field

from backend.prompts.roles import SystemRole


class ChatMessageItem(BaseModel):
    """Single message item in a stateless or caller-provided conversation history."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=32000)


class ChatRequest(BaseModel):
    """Request payload for basic Phase 1 chat completion."""

    message: str = Field(..., min_length=1, max_length=32000)
    history: list[ChatMessageItem] = Field(default_factory=list)
    role: SystemRole = SystemRole.ORBIT_ASSISTANT
    system_prompt: str | None = Field(default=None, max_length=8000)
    provider: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=128)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)


class TokenUsage(BaseModel):
    """Token consumption reported by the LLM provider."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    """Structured response returned by the Phase 1 chat endpoint."""

    reply: str
    provider: str
    model: str
    role: SystemRole
    usage: TokenUsage = Field(default_factory=TokenUsage)


class ProviderReadiness(BaseModel):
    """Configuration readiness report for an LLM provider."""

    provider: str
    configured: bool
    detail: str
    default_model: str | None = None


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    environment: str
    active_provider: ProviderReadiness


class RoleInfo(BaseModel):
    """Metadata describing an available system role."""

    name: SystemRole
    description: str
