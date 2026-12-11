"""Query-type token budgets and effort-based dynamic model routing for ORBIT AI."""

from typing import Literal

from pydantic import BaseModel

from backend.core.config import Settings, get_settings

ReasoningEffort = Literal["auto", "low", "medium", "high"]
QueryType = Literal[
    "chat",
    "memory_recall",
    "task_action",
    "knowledge_rag",
    "web_research",
    "content_creation",
    "multi_step",
]

_HIGH_COMPLEXITY_CUES = (
    "analyze",
    "analyse",
    "compare",
    "comparison",
    "missing",
    "gap",
    "evaluate",
    "architecture",
    "comprehensive",
    "detailed report",
    "technical article",
    "in-depth",
    "trade-off",
    "tradeoff",
    "step by step",
    "step-by-step",
)


class QueryTypeBudget(BaseModel):
    """Token, tool, and iteration budget policy for a specific user query type."""

    intent: QueryType
    auto_tier: Literal["economical", "strong"]
    max_output_tokens: int
    request_token_budget: int
    max_iterations: int
    read_max_chars: int
    top_k: int
    fetch_max_chars: int
    search_max_results: int


QUERY_TYPE_BUDGETS: dict[str, QueryTypeBudget] = {
    "chat": QueryTypeBudget(
        intent="chat",
        auto_tier="economical",
        max_output_tokens=768,
        request_token_budget=4000,
        max_iterations=2,
        read_max_chars=2400,
        top_k=2,
        fetch_max_chars=1500,
        search_max_results=2,
    ),
    "memory_recall": QueryTypeBudget(
        intent="memory_recall",
        auto_tier="economical",
        max_output_tokens=768,
        request_token_budget=4000,
        max_iterations=2,
        read_max_chars=2400,
        top_k=2,
        fetch_max_chars=1500,
        search_max_results=2,
    ),
    "task_action": QueryTypeBudget(
        intent="task_action",
        auto_tier="economical",
        max_output_tokens=640,
        request_token_budget=6000,
        max_iterations=4,
        read_max_chars=2400,
        top_k=2,
        fetch_max_chars=1500,
        search_max_results=2,
    ),
    "knowledge_rag": QueryTypeBudget(
        intent="knowledge_rag",
        auto_tier="economical",
        max_output_tokens=960,
        request_token_budget=8000,
        max_iterations=4,
        read_max_chars=2800,
        top_k=3,
        fetch_max_chars=1500,
        search_max_results=2,
    ),
    "web_research": QueryTypeBudget(
        intent="web_research",
        auto_tier="economical",
        max_output_tokens=1024,
        request_token_budget=8000,
        max_iterations=4,
        read_max_chars=2800,
        top_k=3,
        fetch_max_chars=1800,
        search_max_results=2,
    ),
    "content_creation": QueryTypeBudget(
        intent="content_creation",
        auto_tier="strong",
        max_output_tokens=1536,
        request_token_budget=12000,
        max_iterations=4,
        read_max_chars=3600,
        top_k=3,
        fetch_max_chars=2000,
        search_max_results=3,
    ),
    "multi_step": QueryTypeBudget(
        intent="multi_step",
        auto_tier="strong",
        max_output_tokens=1280,
        request_token_budget=14000,
        max_iterations=5,
        read_max_chars=3200,
        top_k=3,
        fetch_max_chars=1800,
        search_max_results=2,
    ),
}


class EffortProfile(BaseModel):
    """Resolved model and per-turn token/retrieval budget for query type + thinking effort."""

    effort: ReasoningEffort
    groq_reasoning_effort: Literal["low", "medium", "high"] = "low"
    intent: str
    model: str
    fallback_model: str
    max_tokens: int
    request_token_budget: int
    max_iterations: int
    read_max_chars: int
    top_k: int
    fetch_max_chars: int
    search_max_results: int
    reason: str


def get_query_type_budget(intent: str | None) -> QueryTypeBudget:
    """Return the configured QueryTypeBudget for an intent, defaulting cleanly to chat."""
    key = (intent or "chat").strip().lower()
    return QUERY_TYPE_BUDGETS.get(key, QUERY_TYPE_BUDGETS["chat"])


def select_model_for_effort(
    effort: str = "auto",
    *,
    prompt: str = "",
    intent: str | None = None,
    settings: Settings | None = None,
) -> EffortProfile:
    """Select an appropriate Groq model and per-query-type budget for thinking effort."""
    cfg = settings or get_settings()
    strong_model = cfg.orbit_default_model or "openai/gpt-oss-120b"
    economical_model = cfg.orbit_fallback_model or "openai/gpt-oss-20b"

    normalized_effort = (effort or "auto").strip().lower()
    if normalized_effort not in ("auto", "low", "medium", "high"):
        normalized_effort = "auto"

    normalized_intent = (intent or "chat").strip().lower()
    base = get_query_type_budget(normalized_intent)

    if normalized_effort == "low":
        return EffortProfile(
            effort="low",
            groq_reasoning_effort="low",
            intent=base.intent,
            model=economical_model,
            fallback_model=strong_model,
            max_tokens=max(768, min(base.max_output_tokens, 768)),
            request_token_budget=min(base.request_token_budget, 5000),
            max_iterations=min(base.max_iterations, 3),
            read_max_chars=min(base.read_max_chars, 2200),
            top_k=2,
            fetch_max_chars=min(base.fetch_max_chars, 1400),
            search_max_results=2,
            reason=f"explicit_low_fast({base.intent})",
        )

    if normalized_effort == "medium":
        return EffortProfile(
            effort="medium",
            groq_reasoning_effort="low",
            intent=base.intent,
            model=economical_model,
            fallback_model=strong_model,
            max_tokens=max(768, base.max_output_tokens),
            request_token_budget=base.request_token_budget,
            max_iterations=base.max_iterations,
            read_max_chars=base.read_max_chars,
            top_k=base.top_k,
            fetch_max_chars=base.fetch_max_chars,
            search_max_results=base.search_max_results,
            reason=f"explicit_medium_balanced({base.intent})",
        )

    if normalized_effort == "high":
        return EffortProfile(
            effort="high",
            groq_reasoning_effort="medium",
            intent=base.intent,
            model=strong_model,
            fallback_model=economical_model,
            max_tokens=min(2048, max(base.max_output_tokens, 1536)),
            request_token_budget=max(base.request_token_budget, 14000),
            max_iterations=max(base.max_iterations, 5),
            read_max_chars=max(base.read_max_chars, 4500),
            top_k=max(base.top_k, 4),
            fetch_max_chars=max(base.fetch_max_chars, 2400),
            search_max_results=max(base.search_max_results, 3),
            reason=f"explicit_high_deep({base.intent})",
        )

    # Auto mode: honor query-type tier + escalate only on complex analytical signals
    lower_prompt = (prompt or "").lower()
    word_count = len(lower_prompt.split())
    has_complex_cue = any(cue in lower_prompt for cue in _HIGH_COMPLEXITY_CUES)

    if base.auto_tier == "strong" or has_complex_cue or word_count >= 35:
        return EffortProfile(
            effort="auto",
            groq_reasoning_effort="medium",
            intent=base.intent,
            model=strong_model,
            fallback_model=economical_model,
            max_tokens=min(1536, max(base.max_output_tokens, 1152)),
            request_token_budget=max(base.request_token_budget, 10000),
            max_iterations=max(base.max_iterations, 4),
            read_max_chars=max(base.read_max_chars, 3400),
            top_k=max(base.top_k, 3),
            fetch_max_chars=max(base.fetch_max_chars, 1800),
            search_max_results=base.search_max_results,
            reason=f"auto->strong({base.intent})",
        )

    return EffortProfile(
        effort="auto",
        groq_reasoning_effort="low",
        intent=base.intent,
        model=economical_model,
        fallback_model=strong_model,
        max_tokens=base.max_output_tokens,
        request_token_budget=base.request_token_budget,
        max_iterations=base.max_iterations,
        read_max_chars=base.read_max_chars,
        top_k=base.top_k,
        fetch_max_chars=base.fetch_max_chars,
        search_max_results=base.search_max_results,
        reason=f"auto->economical({base.intent})",
    )
