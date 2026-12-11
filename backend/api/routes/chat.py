"""Core chat endpoints for Phase 1."""

from fastapi import APIRouter, Depends

from backend.api.dependencies import get_chat_service, get_llm_factory
from backend.core.llm_factory import LLMFactory
from backend.prompts.roles import SYSTEM_ROLES
from backend.schemas.chat import ChatRequest, ChatResponse, ProviderReadiness, RoleInfo
from backend.services.chat_service import ChatService

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse)
def create_chat_completion(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Run a chat completion through the configured open-weight LLM provider."""
    return chat_service.complete(request)


@router.get("/roles", response_model=list[RoleInfo])
def list_system_roles() -> list[RoleInfo]:
    """List built-in behavioral system roles."""
    return [
        RoleInfo(name=role, description=description)
        for role, description in SYSTEM_ROLES.items()
    ]


@router.get("/providers", response_model=list[str])
def list_providers(
    llm_factory: LLMFactory = Depends(get_llm_factory),
) -> list[str]:
    """List registered LLM providers in LLMFactory."""
    return llm_factory.available_providers()


@router.get("/providers/readiness", response_model=list[ProviderReadiness])
def list_provider_readiness(
    llm_factory: LLMFactory = Depends(get_llm_factory),
) -> list[ProviderReadiness]:
    """Inspect configuration readiness across Groq, Hugging Face, and Ollama providers."""
    return [ProviderReadiness(**item) for item in llm_factory.check_all_providers_readiness()]
