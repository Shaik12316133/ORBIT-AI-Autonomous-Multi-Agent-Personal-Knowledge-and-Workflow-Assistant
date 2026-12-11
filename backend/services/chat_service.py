"""Core conversational service powered by LangChain and open-weight Groq models."""

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from backend.core.config import Settings, get_settings
from backend.core.exceptions import LLMInvocationError, OrbitError
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.logging import get_logger
from backend.prompts.roles import get_system_role_prompt
from backend.prompts.templates import PromptRegistry
from backend.schemas.chat import ChatMessageItem, ChatRequest, ChatResponse, TokenUsage

logger = get_logger("chat_service")


def _to_langchain_messages(history: list[ChatMessageItem]) -> list[BaseMessage]:
    """Convert API message DTOs into LangChain BaseMessage objects."""
    converted: list[BaseMessage] = []
    for item in history:
        if item.role == "user":
            converted.append(HumanMessage(content=item.content))
        else:
            converted.append(AIMessage(content=item.content))
    return converted


def _extract_token_usage(ai_message: AIMessage) -> TokenUsage:
    """Extract token counts from LangChain usage_metadata or response_metadata."""
    usage_meta = getattr(ai_message, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        input_tokens = int(usage_meta.get("input_tokens", 0) or 0)
        output_tokens = int(usage_meta.get("output_tokens", 0) or 0)
        total_tokens = int(
            usage_meta.get("total_tokens", input_tokens + output_tokens) or 0
        )
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    resp_meta: dict[str, Any] = getattr(ai_message, "response_metadata", {}) or {}
    token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
    if isinstance(token_usage, dict):
        input_tokens = int(token_usage.get("prompt_tokens", 0) or 0)
        output_tokens = int(token_usage.get("completion_tokens", 0) or 0)
        total_tokens = int(
            token_usage.get("total_tokens", input_tokens + output_tokens) or 0
        )
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    return TokenUsage()


class ChatService:
    """Stateless Phase 1 conversational engine delegating to LLMFactory."""

    def __init__(
        self,
        llm_factory: LLMFactory | None = None,
        prompt_registry: PromptRegistry | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._prompt_registry = prompt_registry or PromptRegistry()
        self._chat_prompt = self._prompt_registry.build_chat_prompt(include_history=True)

    def complete(self, request: ChatRequest) -> ChatResponse:
        """Execute a single chat turn with optional caller-supplied history and parameters."""
        provider_name = (
            request.provider or self._settings.orbit_llm_provider
        ).strip().lower()
        model_name = request.model or self._settings.orbit_default_model

        llm_config = LLMConfig(
            provider=provider_name,
            model=model_name,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        system_prompt = get_system_role_prompt(
            role=request.role,
            custom_system_prompt=request.system_prompt,
        )
        lc_history = _to_langchain_messages(request.history)
        formatted_messages = self._chat_prompt.format_messages(
            system_prompt=system_prompt,
            history=lc_history,
            user_input=request.message,
        )

        logger.info(
            "Invoking chat completion provider=%s model=%s role=%s history_len=%d",
            provider_name,
            model_name,
            request.role.value,
            len(lc_history),
        )

        try:
            ai_message, actual_model, _ = self._llm_factory.invoke_with_fallback(
                formatted_messages,
                config=llm_config,
                fallback_model=self._settings.orbit_fallback_model,
            )
        except OrbitError:
            raise
        except Exception as exc:
            logger.exception("Chat completion failed for provider=%s", provider_name)
            raise LLMInvocationError(provider_name, str(exc)) from exc

        content = (
            ai_message.content
            if isinstance(ai_message.content, str)
            else str(ai_message.content)
        )
        usage = _extract_token_usage(ai_message)
        logger.info(
            "Chat completion succeeded provider=%s model=%s total_tokens=%d",
            provider_name,
            actual_model,
            usage.total_tokens,
        )

        return ChatResponse(
            reply=content,
            provider=provider_name,
            model=actual_model,
            role=request.role,
            usage=usage,
        )
