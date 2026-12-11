"""Model-aware token counting, context-window checks, and cost estimation."""

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import tiktoken
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field

from backend.core.logging import get_logger

logger = get_logger("token_tracker")


class ModelProfile(BaseModel):
    """Tokenizer, context window, pricing, and rate-limit metadata for an LLM model."""

    model_id: str
    encoding_name: str = "cl100k_base"
    context_window: int = 8192
    # Approximate USD per 1,000,000 tokens (configurable via register_model_profile)
    input_cost_per_1m_usd: float = 0.0
    output_cost_per_1m_usd: float = 0.0
    daily_token_limit: int | None = None
    tpm_limit: int | None = None
    daily_request_limit: int | None = None


DEFAULT_MODEL_PROFILES: dict[str, ModelProfile] = {
    "openai/gpt-oss-20b": ModelProfile(
        model_id="openai/gpt-oss-20b",
        encoding_name="o200k_harmony",
        context_window=131072,
        input_cost_per_1m_usd=0.075,
        output_cost_per_1m_usd=0.30,
        daily_token_limit=200000,
        tpm_limit=8000,
        daily_request_limit=1000,
    ),
    "openai/gpt-oss-120b": ModelProfile(
        model_id="openai/gpt-oss-120b",
        encoding_name="o200k_harmony",
        context_window=131072,
        input_cost_per_1m_usd=0.15,
        output_cost_per_1m_usd=0.60,
        daily_token_limit=200000,
        tpm_limit=8000,
        daily_request_limit=1000,
    ),
    "llama-3.3-70b-versatile": ModelProfile(
        model_id="llama-3.3-70b-versatile",
        encoding_name="cl100k_base",
        context_window=131072,
        input_cost_per_1m_usd=0.59,
        output_cost_per_1m_usd=0.79,
        daily_token_limit=100000,
        tpm_limit=12000,
        daily_request_limit=1000,
    ),
    "llama-3.1-8b-instant": ModelProfile(
        model_id="llama-3.1-8b-instant",
        encoding_name="cl100k_base",
        context_window=131072,
        input_cost_per_1m_usd=0.05,
        output_cost_per_1m_usd=0.08,
        daily_token_limit=500000,
        tpm_limit=6000,
        daily_request_limit=14400,
    ),
    "qwen/qwen3-32b": ModelProfile(
        model_id="qwen/qwen3-32b",
        encoding_name="cl100k_base",
        context_window=131072,
        input_cost_per_1m_usd=0.29,
        output_cost_per_1m_usd=0.59,
        daily_token_limit=500000,
        tpm_limit=6000,
        daily_request_limit=1000,
    ),
    "qwen/qwen3.8-27b": ModelProfile(
        model_id="qwen/qwen3.8-27b",
        encoding_name="cl100k_base",
        context_window=131072,
        input_cost_per_1m_usd=0.25,
        output_cost_per_1m_usd=0.50,
        daily_token_limit=None,
        tpm_limit=1000,
        daily_request_limit=None,
    ),
}


class SessionUsageSummary(BaseModel):
    """Cumulative token and estimated cost ledger for a conversation session."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    turn_count: int = 0
    summarization_count: int = 0

    def record_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        *,
        increment_turn: bool = True,
        increment_summary: bool = False,
    ) -> None:
        """Accumulate token and cost metrics for one LLM call."""
        self.input_tokens += max(0, input_tokens)
        self.output_tokens += max(0, output_tokens)
        self.total_tokens = self.input_tokens + self.output_tokens
        self.estimated_cost_usd = round(self.estimated_cost_usd + max(0.0, cost_usd), 8)
        if increment_turn:
            self.turn_count += 1
        if increment_summary:
            self.summarization_count += 1


@lru_cache(maxsize=16)
def _load_tiktoken_encoding(encoding_name: str) -> tiktoken.Encoding | None:
    """Load and cache a tiktoken encoding, returning None if unavailable."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception as exc:
        logger.warning(
            "Unable to load tiktoken encoding '%s': %s; falling back.",
            encoding_name,
            exc,
        )
        if encoding_name != "cl100k_base":
            try:
                return tiktoken.get_encoding("cl100k_base")
            except Exception:
                return None
        return None


class TokenEngine:
    """Model-aware tokenizer, context-window validator, and cost estimator."""

    def __init__(
        self,
        profiles: dict[str, ModelProfile] | None = None,
    ) -> None:
        self._profiles: dict[str, ModelProfile] = dict(DEFAULT_MODEL_PROFILES)
        if profiles:
            self._profiles.update(profiles)

    def register_model_profile(self, profile: ModelProfile) -> None:
        """Register or override a model profile for tokenization and pricing."""
        self._profiles[profile.model_id] = profile

    def get_model_profile(self, model_name: str) -> ModelProfile:
        """Resolve exact or family-matched ModelProfile for a model identifier."""
        normalized = model_name.strip()
        if normalized in self._profiles:
            return self._profiles[normalized]

        lowered = normalized.lower()
        if "gpt-oss" in lowered:
            encoding_name = "o200k_harmony"
        elif "gpt-4o" in lowered or "o1" in lowered or "o3" in lowered:
            encoding_name = "o200k_base"
        else:
            encoding_name = "cl100k_base"

        return ModelProfile(model_id=normalized, encoding_name=encoding_name)

    def select_encoding_name(self, model_name: str) -> str:
        """Return the tokenizer encoding name chosen for the given model."""
        return self.get_model_profile(model_name).encoding_name

    def count_text_tokens(self, text: str, model_name: str) -> int:
        """Count tokens in a plain string using the model's selected tokenizer."""
        if not text:
            return 0
        encoding_name = self.select_encoding_name(model_name)
        enc = _load_tiktoken_encoding(encoding_name)
        if enc is not None:
            return len(enc.encode(text))
        # Offline fallback if BPE table cannot be fetched
        return max(1, (len(text) + 3) // 4)

    def count_messages_tokens(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        model_name: str,
    ) -> int:
        """Count prompt tokens across a list of messages including chat framing overhead."""
        total = 2  # Assistant reply priming overhead
        for msg in messages:
            if isinstance(msg, BaseMessage):
                role = msg.type
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
            else:
                role = str(msg.get("role", "user"))
                content = str(msg.get("content", ""))
            total += 4  # Per-message framing tokens
            total += self.count_text_tokens(role, model_name)
            total += self.count_text_tokens(content, model_name)
        return total

    def estimate_cost(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Calculate estimated USD cost from input and output token counts."""
        profile = self.get_model_profile(model_name)
        in_cost = (max(0, input_tokens) / 1_000_000) * profile.input_cost_per_1m_usd
        out_cost = (max(0, output_tokens) / 1_000_000) * profile.output_cost_per_1m_usd
        return round(in_cost + out_cost, 8)

    def check_context_window(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        model_name: str,
        reserved_output_tokens: int,
        configured_window: int | None = None,
    ) -> tuple[bool, int, int]:
        """Verify whether messages + output reservation fit inside the context limit.

        Returns (fits, prompt_tokens, available_input_tokens).
        """
        profile = self.get_model_profile(model_name)
        effective_window = (
            min(profile.context_window, configured_window)
            if configured_window is not None
            else profile.context_window
        )
        available_input = max(1, effective_window - max(0, reserved_output_tokens))
        prompt_tokens = self.count_messages_tokens(messages, model_name)
        return prompt_tokens <= available_input, prompt_tokens, available_input
