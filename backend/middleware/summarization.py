"""Configurable summarization middleware for LangChain agents and message lists."""

from collections.abc import Sequence

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from backend.core.config import Settings, get_settings
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.token_tracker import TokenEngine
from backend.schemas.middleware import MiddlewareConfig


class SummarizationMiddlewareAdapter:
    """Provides both LangChain SummarizationMiddleware and standalone message compression."""

    def __init__(
        self,
        config: MiddlewareConfig,
        *,
        llm_factory: LLMFactory | None = None,
        token_engine: TokenEngine | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._config = config
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._token_engine = token_engine or TokenEngine()

    def build_langchain_middleware(self) -> SummarizationMiddleware:
        """Build LangChain SummarizationMiddleware configured from MiddlewareConfig."""
        model_name = (
            self._settings.orbit_summarizer_model or self._settings.orbit_fallback_model
        )
        llm = self._llm_factory.create_chat_model(
            LLMConfig(model=model_name, temperature=0.1, max_tokens=512)
        )
        return SummarizationMiddleware(
            model=llm,
            trigger=("tokens", self._config.summarization_trigger_tokens),
            keep=("messages", self._config.summarization_keep_messages),
        )

    def compress_messages_if_needed(
        self,
        messages: Sequence[BaseMessage],
        *,
        model_name: str | None = None,
    ) -> tuple[list[BaseMessage], bool]:
        """Summarize older messages into one SystemMessage summary if above token threshold."""
        if not self._config.enable_summarization:
            return list(messages), False

        keep = self._config.summarization_keep_messages
        if len(messages) <= keep:
            return list(messages), False

        target_model = model_name or self._settings.orbit_default_model
        total_tokens = self._token_engine.count_messages_tokens(messages, target_model)
        if total_tokens < self._config.summarization_trigger_tokens:
            return list(messages), False

        older = list(messages[:-keep])
        recent = list(messages[-keep:])
        transcript = "\n".join(
            f"{m.type.upper()}: {m.content if isinstance(m.content, str) else str(m.content)}"
            for m in older
        )
        summary_msg, _, _ = self._llm_factory.invoke_with_fallback(
            [
                SystemMessage(
                    content="Summarize these earlier conversation messages concisely, preserving key facts and decisions."
                ),
                HumanMessage(content=transcript),
            ],
            config=LLMConfig(
                model=self._settings.orbit_summarizer_model
                or self._settings.orbit_fallback_model,
                temperature=0.1,
                max_tokens=400,
            ),
            fallback_model=self._settings.orbit_default_model,
        )
        summary_text = (
            summary_msg.content
            if isinstance(summary_msg.content, str)
            else str(summary_msg.content)
        ).strip()
        return [
            SystemMessage(content=f"Earlier conversation summary:\n{summary_text}"),
            *recent,
        ], True
