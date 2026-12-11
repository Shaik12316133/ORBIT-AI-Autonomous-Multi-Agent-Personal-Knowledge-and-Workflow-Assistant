"""Pydantic schemas for sentiment, intent/topic classification, and structured task plans."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

SentimentLabel = Literal["positive", "negative", "neutral"]
UrgencyLabel = Literal["low", "medium", "high"]
IntentLabel = Literal[
    "chat",
    "knowledge_rag",
    "web_research",
    "task_action",
    "content_creation",
    "memory_recall",
    "multi_step",
]
TopicLabel = Literal[
    "technology",
    "business",
    "research",
    "productivity",
    "personal",
    "finance",
    "health",
    "general",
]
AgentName = Literal[
    "knowledge_agent",
    "research_agent",
    "action_agent",
    "content_agent",
]
EntityType = Literal[
    "person",
    "organization",
    "date",
    "time",
    "product",
    "technology",
    "location",
    "document",
    "action_target",
    "other",
]


class AnalyzeInputRequest(BaseModel):
    """Input payload for sentiment, intent/topic classification, and task planning."""

    text: str = Field(..., min_length=1, max_length=16000)
    reference_date: str | None = Field(
        default=None,
        description="Optional ISO date (YYYY-MM-DD) for resolving relative dates like 'tomorrow'.",
    )


class SentimentResult(BaseModel):
    """Output of the dedicated SentimentClassifier."""

    sentiment: SentimentLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    scores: dict[str, float] = Field(default_factory=dict)
    urgency: UrgencyLabel = "low"
    strategy: Literal["hf_nli_pipeline", "hf_sequence_pipeline", "llm_prompt_fallback"]


class IntentResult(BaseModel):
    """Output of IntentAndTopicClassifier combining NLI zero-shot and LLM fallback."""

    intent: IntentLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    candidate_scores: dict[str, float] = Field(default_factory=dict)
    topic: TopicLabel
    topic_confidence: float = Field(..., ge=0.0, le=1.0)
    used_fallback: bool = False
    strategy: Literal["nli_zero_shot", "llm_prompt_fallback", "hybrid"]


class ExtractedEntity(BaseModel):
    """Named entity, date, or target extracted from a user instruction."""

    text: str
    entity_type: EntityType = "other"


class StructuredTaskItem(BaseModel):
    """Actionable structured task extracted from natural language."""

    task: str = Field(..., min_length=1)
    priority: Literal["low", "medium", "high"] = "medium"
    due_date: str | None = None
    actions: list[str] = Field(default_factory=list)
    requires_approval: bool = False


class TaskPlan(BaseModel):
    """Validated execution plan produced by StructuredTaskPlanner."""

    intent: IntentLabel
    sentiment: SentimentLabel
    topic: TopicLabel
    objective: str = Field(..., min_length=1)
    subtasks: list[str] = Field(default_factory=list, min_length=1)
    recommended_agents: list[AgentName] = Field(default_factory=list)
    entities: list[ExtractedEntity] = Field(default_factory=list)
    tasks: list[StructuredTaskItem] = Field(default_factory=list)
    requires_approval: bool = False
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class InputAnalysisResponse(BaseModel):
    """Combined response returned by InputProcessingService and /api/v1/planning/analyze."""

    raw_input: str
    reference_date: str = Field(default_factory=lambda: date.today().isoformat())
    sentiment: SentimentResult
    classification: IntentResult
    plan: TaskPlan
