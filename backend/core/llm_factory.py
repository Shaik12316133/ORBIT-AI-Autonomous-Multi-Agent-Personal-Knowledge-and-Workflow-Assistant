"""Scalable, provider-agnostic LLM factory for open-weight/open-source models."""

import json
import re
import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from backend.core.config import Settings, get_settings
from backend.core.exceptions import (
    LLMInvocationError,
    ProviderNotConfiguredError,
    UnsupportedProviderError,
)
from backend.core.logging import get_logger
from backend.core.providers import (
    build_huggingface_chat_model,
    build_ollama_chat_model,
    check_huggingface_readiness,
    check_ollama_readiness,
)

logger = get_logger("llm_factory")

TModel = TypeVar("TModel", bound=BaseModel)

ProviderBuilder = Callable[["LLMConfig", Settings], BaseChatModel]
ProviderReadinessChecker = Callable[[Settings], tuple[bool, str]]


_RETRY_AFTER_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)s\b", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse the first JSON object from model text."""
    text = _THINK_TAG_RE.sub("", raw_text).strip()
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object.")
    return parsed


def extract_short_retry_seconds(exc: Exception, max_wait: float = 5.0) -> float | None:
    """Return brief retry delay in seconds for short TPM 429s, or None for multi-minute TPD."""
    match = _RETRY_AFTER_RE.search(str(exc))
    if not match:
        return None
    delay = float(match.group(1))
    if 0.0 < delay <= max_wait:
        return delay + 0.3
    return None


class LLMConfig(BaseModel):
    """Per-call or per-agent LLM generation configuration."""

    provider: str | None = Field(
        default=None, description="Registered provider key (e.g. 'groq')."
    )
    model: str | None = Field(
        default=None, description="Model identifier supported by the target provider."
    )
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    timeout_seconds: float | None = Field(default=None, gt=0.0)
    max_retries: int | None = Field(default=None, ge=0, le=5)
    streaming: bool = False
    reasoning_effort: str | None = Field(
        default=None,
        description="Optional reasoning effort override for reasoning models (e.g. 'low', 'medium', 'high').",
    )


def _build_groq_chat_model(config: LLMConfig, settings: Settings) -> BaseChatModel:
    """Instantiate a ChatGroq client from resolved config and settings."""
    if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value().strip():
        raise ProviderNotConfiguredError("groq", "GROQ_API_KEY is missing or empty.")

    model_name = config.model or settings.orbit_default_model
    temperature = (
        config.temperature
        if config.temperature is not None
        else settings.orbit_default_temperature
    )
    max_tokens = (
        config.max_tokens
        if config.max_tokens is not None
        else settings.orbit_default_max_tokens
    )
    timeout = (
        config.timeout_seconds
        if config.timeout_seconds is not None
        else settings.orbit_request_timeout_seconds
    )
    max_retries = (
        config.max_retries
        if config.max_retries is not None
        else settings.orbit_max_retries
    )

    logger.debug(
        "Creating ChatGroq model=%s temperature=%s max_tokens=%s reasoning=%s streaming=%s",
        model_name,
        temperature,
        max_tokens,
        config.reasoning_effort,
        config.streaming,
    )

    groq_kwargs: dict[str, Any] = {}
    if "gpt-oss" in model_name.lower():
        groq_kwargs["reasoning_effort"] = config.reasoning_effort or "low"

    return ChatGroq(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=max_retries,
        streaming=config.streaming,
        api_key=settings.groq_api_key,
        **groq_kwargs,
    )


def _check_groq_readiness(settings: Settings) -> tuple[bool, str]:
    """Verify whether Groq API credentials are present."""
    if settings.groq_api_key and settings.groq_api_key.get_secret_value().strip():
        return True, "GROQ_API_KEY configured"
    return False, "GROQ_API_KEY is missing"


class LLMFactory:
    """Registry-backed factory creating LangChain BaseChatModel instances.

    Designed so Groq serves open-weight models today while remote open-source
    providers (e.g., Hugging Face Inference API, Ollama HTTP API) can be
    registered cleanly via `register_provider` without altering downstream agents.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._builders: dict[str, ProviderBuilder] = {}
        self._readiness_checks: dict[str, ProviderReadinessChecker] = {}

        # Register built-in open-source LLM provider wrappers
        self.register_provider("groq", _build_groq_chat_model, _check_groq_readiness)
        self.register_provider(
            "huggingface", build_huggingface_chat_model, check_huggingface_readiness
        )
        self.register_provider("ollama", build_ollama_chat_model, check_ollama_readiness)

    def register_provider(
        self,
        name: str,
        builder: ProviderBuilder,
        readiness_check: ProviderReadinessChecker | None = None,
    ) -> None:
        """Register an open-source LLM provider wrapper under a normalized key."""
        key = name.strip().lower()
        self._builders[key] = builder
        if readiness_check is not None:
            self._readiness_checks[key] = readiness_check

    def available_providers(self) -> list[str]:
        """Return sorted list of registered provider names."""
        return sorted(self._builders.keys())

    def check_provider_readiness(self, provider: str | None = None) -> dict[str, Any]:
        """Report configuration readiness for a provider without making paid API calls."""
        target = (provider or self._settings.orbit_llm_provider).strip().lower()
        if target not in self._builders:
            raise UnsupportedProviderError(target, self.available_providers())

        checker = self._readiness_checks.get(target)
        if checker is None:
            return {"provider": target, "configured": True, "detail": "No extra check"}

        configured, detail = checker(self._settings)
        default_model_map = {
            "groq": self._settings.orbit_default_model,
            "huggingface": self._settings.orbit_hf_default_model,
            "ollama": self._settings.orbit_ollama_default_model,
        }
        return {
            "provider": target,
            "configured": configured,
            "detail": detail,
            "default_model": default_model_map.get(target, self._settings.orbit_default_model),
        }

    def check_all_providers_readiness(self) -> list[dict[str, Any]]:
        """Return configuration readiness reports for every registered provider."""
        return [self.check_provider_readiness(p) for p in self.available_providers()]

    def create_chat_model(
        self,
        config: LLMConfig | None = None,
        **overrides: Any,
    ) -> BaseChatModel:
        """Build a BaseChatModel for the requested provider and generation parameters."""
        base_config = config or LLMConfig()
        merged = base_config.model_copy(
            update={k: v for k, v in overrides.items() if v is not None}
        )
        provider_key = (
            merged.provider or self._settings.orbit_llm_provider
        ).strip().lower()

        builder = self._builders.get(provider_key)
        if builder is None:
            raise UnsupportedProviderError(provider_key, self.available_providers())

        return builder(merged, self._settings)

    def create_resilient_chat_model(
        self,
        config: LLMConfig | None = None,
        *,
        fallback_model: str | None = None,
        **overrides: Any,
    ) -> Runnable[Any, Any]:
        """Build primary large-parameter model with automatic smaller-model fallback."""
        base_config = config or LLMConfig()
        merged = base_config.model_copy(
            update={k: v for k, v in overrides.items() if v is not None}
        )
        primary_name = merged.model or self._settings.orbit_default_model
        fb_name = fallback_model or self._settings.orbit_fallback_model

        primary_llm = self.create_chat_model(merged.model_copy(update={"model": primary_name}))
        if fb_name and fb_name != primary_name:
            fb_llm = self.create_chat_model(merged.model_copy(update={"model": fb_name}))
            return primary_llm.with_fallbacks([fb_llm])
        return primary_llm

    def get_candidate_models(
        self,
        primary_model: str | None = None,
        fallback_model: str | None = None,
    ) -> list[tuple[str, bool]]:
        """Build deduplicated ordered [(model_name, is_fallback)] list for same-provider calls."""
        primary = primary_model or self._settings.orbit_default_model
        fb1 = fallback_model or self._settings.orbit_fallback_model
        fb2 = self._settings.orbit_secondary_fallback_model

        ordered: list[tuple[str, bool]] = [(primary, False)]
        for extra in (fb1, fb2):
            if extra and all(m != extra for m, _ in ordered):
                ordered.append((extra, True))
        return ordered

    def get_candidate_targets(
        self,
        *,
        primary_provider: str | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
    ) -> list[tuple[str, str, bool]]:
        """Build ordered [(provider, model, is_fallback)] across primary & remote fallback providers."""
        prov = (primary_provider or self._settings.orbit_llm_provider).strip().lower()
        targets: list[tuple[str, str, bool]] = []

        if prov == "groq":
            for m, is_fb in self.get_candidate_models(primary_model, fallback_model):
                targets.append((prov, m, is_fb))
        else:
            default_for_prov = (
                self._settings.orbit_hf_default_model
                if prov == "huggingface"
                else self._settings.orbit_ollama_default_model
                if prov == "ollama"
                else self._settings.orbit_default_model
            )
            targets.append((prov, primary_model or default_for_prov, False))

        fb_prov = (self._settings.orbit_fallback_provider or "").strip().lower()
        if fb_prov and fb_prov in self._builders and fb_prov != prov:
            readiness = self.check_provider_readiness(fb_prov)
            if readiness["configured"]:
                fb_prov_model = (
                    self._settings.orbit_fallback_provider_model
                    or readiness.get("default_model")
                    or self._settings.orbit_default_model
                )
                targets.append((fb_prov, fb_prov_model, True))

        return targets

    def invoke_with_fallback(
        self,
        messages: Sequence[BaseMessage],
        *,
        config: LLMConfig | None = None,
        fallback_model: str | None = None,
    ) -> tuple[AIMessage, str, bool]:
        """Invoke primary model and fall back across smaller models and configured remote providers."""
        base = config or LLMConfig()
        provider = (base.provider or self._settings.orbit_llm_provider).strip().lower()
        targets = self.get_candidate_targets(
            primary_provider=provider,
            primary_model=base.model,
            fallback_model=fallback_model,
        )

        last_exc: Exception | None = None
        for cand_provider, model_name, is_fb in targets:
            llm = self.create_chat_model(
                base.model_copy(update={"provider": cand_provider, "model": model_name})
            )
            for attempt in range(2):
                try:
                    ai_msg = llm.invoke(list(messages))
                    text_out = (
                        ai_msg.content
                        if isinstance(ai_msg.content, str)
                        else str(ai_msg.content)
                    )
                    if not text_out.strip():
                        raise ValueError(
                            f"Model '{model_name}' returned empty content (finish_reason={ai_msg.response_metadata.get('finish_reason')})."
                        )
                    return ai_msg, model_name, is_fb
                except Exception as exc:
                    last_exc = exc
                    short_wait = extract_short_retry_seconds(exc) if attempt == 0 else None
                    if short_wait is not None:
                        logger.info(
                            "Brief TPM limit on '%s/%s'; retrying in %.2fs",
                            cand_provider,
                            model_name,
                            short_wait,
                        )
                        time.sleep(short_wait)
                        continue
                    logger.warning(
                        "Target '%s/%s' failed (%s); trying next fallback if available",
                        cand_provider,
                        model_name,
                        exc,
                    )
                    break

        raise LLMInvocationError(provider, str(last_exc)) from last_exc

    def invoke_structured_with_fallback(
        self,
        schema: type[TModel],
        messages: Sequence[BaseMessage],
        *,
        config: LLMConfig | None = None,
        fallback_model: str | None = None,
    ) -> tuple[TModel, str, bool]:
        """Invoke structured JSON output across primary, smaller-model, and remote fallbacks."""
        base = config or LLMConfig(temperature=0.1)
        provider = (base.provider or self._settings.orbit_llm_provider).strip().lower()
        targets = self.get_candidate_targets(
            primary_provider=provider,
            primary_model=base.model,
            fallback_model=fallback_model,
        )

        last_error: Exception | None = None
        for cand_provider, model_name, is_fallback in targets:
            llm = self.create_chat_model(
                base.model_copy(update={"provider": cand_provider, "model": model_name})
            )
            skip_model = False
            for method in ("json_schema", "function_calling", "raw_json_validate"):
                if skip_model:
                    break
                for attempt in range(2):
                    try:
                        if method == "raw_json_validate":
                            schema_json = json.dumps(schema.model_json_schema())
                            augmented = [
                                SystemMessage(
                                    content=(
                                        "Respond ONLY with a valid JSON object matching this JSON Schema "
                                        "(no markdown prose, no extra text):\n"
                                        f"{schema_json}"
                                    )
                                ),
                                *list(messages),
                            ]
                            ai_msg = llm.invoke(augmented)
                            raw_text = (
                                ai_msg.content
                                if isinstance(ai_msg.content, str)
                                else str(ai_msg.content)
                            )
                            parsed = _extract_json_object(raw_text)
                            if len(parsed) == 1 and isinstance(next(iter(parsed.values())), dict):
                                inner = next(iter(parsed.values()))
                                try:
                                    result = schema.model_validate(parsed)
                                except Exception:
                                    result = schema.model_validate(inner)
                            else:
                                result = schema.model_validate(parsed)
                        else:
                            structured = llm.with_structured_output(schema, method=method)
                            result = structured.invoke(list(messages))

                        if result is not None:
                            if is_fallback:
                                logger.info(
                                    "Structured output succeeded on fallback target=%s/%s method=%s",
                                    cand_provider,
                                    model_name,
                                    method,
                                )
                            return result, model_name, is_fallback
                    except Exception as exc:
                        last_error = exc
                        short_wait = extract_short_retry_seconds(exc) if attempt == 0 else None
                        if short_wait is not None:
                            logger.info(
                                "Brief TPM limit on '%s/%s' (%s); retrying in %.2fs",
                                cand_provider,
                                model_name,
                                method,
                                short_wait,
                            )
                            time.sleep(short_wait)
                            continue
                        logger.warning(
                            "Structured output failed target=%s/%s method=%s: %s",
                            cand_provider,
                            model_name,
                            method,
                            exc,
                        )
                        if "rate_limit_exceeded" in str(exc) or "429" in str(exc):
                            skip_model = True
                        break

        raise LLMInvocationError(
            provider,
            f"Structured output for {schema.__name__} failed across {targets}: {last_error}",
        )
