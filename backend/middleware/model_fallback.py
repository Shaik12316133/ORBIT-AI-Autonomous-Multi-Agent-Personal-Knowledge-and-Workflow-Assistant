"""Configurable model fallback resolution middleware."""

from backend.core.config import Settings, get_settings
from backend.core.llm_factory import LLMFactory


class ModelFallbackMiddleware:
    """Resolves ordered (provider, model, is_fallback) targets for agents and graphs."""

    def __init__(
        self,
        *,
        llm_factory: LLMFactory | None = None,
        settings: Settings | None = None,
        override_targets: list[tuple[str, str, bool]] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._override_targets = override_targets

    def resolve_targets(
        self,
        *,
        primary_provider: str | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        allow_qwen_tools: bool = True,
    ) -> list[tuple[str, str, bool]]:
        """Return ordered provider/model fallback targets."""
        if self._override_targets is not None:
            return list(self._override_targets)

        targets = self._llm_factory.get_candidate_targets(
            primary_provider=primary_provider,
            primary_model=primary_model or self._settings.orbit_default_model,
            fallback_model=fallback_model,
        )
        if not allow_qwen_tools:
            targets = [
                (p, m, fb)
                for p, m, fb in targets
                if not (p == "groq" and m.startswith("qwen/"))
            ]
        return targets
