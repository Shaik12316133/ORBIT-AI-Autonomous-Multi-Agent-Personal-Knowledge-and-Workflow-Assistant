"""NLI zero-shot and prompt-fallback intent and topic classifier."""

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from backend.classifiers.hf_pipelines import get_hf_pipeline
from backend.core.config import Settings, get_settings
from backend.core.exceptions import ClassificationError
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.logging import get_logger
from backend.schemas.planning import IntentLabel, IntentResult, TopicLabel

logger = get_logger("intent_classifier")

_INTENT_HYPOTHESES: dict[str, IntentLabel] = {
    "general conversation, greeting, or direct question": "chat",
    "answering questions from uploaded PDFs or personal documents": "knowledge_rag",
    "researching, searching online, or comparing frameworks, tools, or services": "web_research",
    "creating a task, reminder, or drafting an email or action": "task_action",
    "writing, drafting, or revising an article, essay, or blog post": "content_creation",
    "recalling past conversations, preferences, or prior decisions": "memory_recall",
    "a multi-step workflow combining research, comparison, and action": "multi_step",
}

_TOPIC_HYPOTHESES: dict[str, TopicLabel] = {
    "software engineering, AI, or technology": "technology",
    "business operations, marketing, or quotations": "business",
    "academic or technical research and analysis": "research",
    "tasks, reminders, scheduling, or productivity": "productivity",
    "personal planning or travel": "personal",
    "finance, pricing, or budgets": "finance",
    "health, medicine, or wellness": "health",
    "general everyday topics": "general",
}


class _LLMClassificationOutput(BaseModel):
    intent: IntentLabel
    topic: TopicLabel
    confidence: float = Field(..., ge=0.0, le=1.0)


class IntentAndTopicClassifier:
    """Classifies user intent and topic using DistilBERT-MNLI NLI + Groq LLM fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)

    def classify(self, text: str) -> IntentResult:
        """Classify primary user intent and domain topic with confidence fallback."""
        cleaned = text.strip()
        if not cleaned:
            raise ClassificationError("Input text for intent classification cannot be empty.")

        # Zero-API fast path for ultra-short greetings/acknowledgments
        lowered = cleaned.lower().rstrip("!.?, ")
        if lowered in {"hi", "hello", "hey", "ok", "okay", "thanks", "thank you", "bye", "good morning", "good evening"}:
            return IntentResult(
                intent="chat",
                confidence=0.95,
                candidate_scores={"chat": 0.95},
                topic="general",
                topic_confidence=0.9,
                used_fallback=False,
                strategy="nli_zero_shot",
            )

        hf_token = (
            self._settings.hf_token.get_secret_value()
            if self._settings.hf_token
            else None
        )
        nli = get_hf_pipeline(
            "zero-shot-classification",
            self._settings.orbit_nli_model,
            hf_token=hf_token,
        )

        intent_raw = nli(
            cleaned,
            candidate_labels=list(_INTENT_HYPOTHESES.keys()),
            hypothesis_template="This user request involves {}.",
            multi_label=False,
        )
        intent_scores: dict[str, float] = {}
        for phrase, score in zip(
            intent_raw["labels"], intent_raw["scores"], strict=True
        ):
            intent_scores[_INTENT_HYPOTHESES[phrase]] = round(float(score), 4)

        sorted_intents = sorted(
            intent_scores.items(), key=lambda kv: kv[1], reverse=True
        )
        top_intent: IntentLabel = sorted_intents[0][0]  # type: ignore[assignment]
        top_score = sorted_intents[0][1]
        second_score = sorted_intents[1][1] if len(sorted_intents) > 1 else 0.0
        margin = top_score - second_score

        topic_raw = nli(
            cleaned,
            candidate_labels=list(_TOPIC_HYPOTHESES.keys()),
            hypothesis_template="The subject domain of this request is {}.",
            multi_label=False,
        )
        topic_scores: dict[str, float] = {}
        for phrase, score in zip(
            topic_raw["labels"], topic_raw["scores"], strict=True
        ):
            topic_scores[_TOPIC_HYPOTHESES[phrase]] = round(float(score), 4)

        top_topic: TopicLabel = max(topic_scores, key=lambda k: topic_scores[k])  # type: ignore[assignment]
        top_topic_score = topic_scores[top_topic]

        needs_fallback = (
            top_score < self._settings.orbit_intent_confidence_threshold
            or margin < self._settings.orbit_intent_margin_threshold
        )

        if not needs_fallback:
            return IntentResult(
                intent=top_intent,
                confidence=top_score,
                candidate_scores=intent_scores,
                topic=top_topic,
                topic_confidence=top_topic_score,
                used_fallback=False,
                strategy="nli_zero_shot",
            )

        logger.info(
            "NLI intent confidence=%.3f margin=%.3f triggered LLM fallback",
            top_score,
            margin,
        )
        llm_out = self._llm_prompt_classify(cleaned)
        if llm_out is None:
            return IntentResult(
                intent=top_intent,
                confidence=top_score,
                candidate_scores=intent_scores,
                topic=top_topic,
                topic_confidence=top_topic_score,
                used_fallback=False,
                strategy="nli_zero_shot",
            )

        return IntentResult(
            intent=llm_out.intent,
            confidence=round(float(llm_out.confidence), 4),
            candidate_scores=intent_scores,
            topic=llm_out.topic,
            topic_confidence=top_topic_score,
            used_fallback=True,
            strategy="hybrid",
        )

    def _llm_prompt_classify(self, text: str) -> _LLMClassificationOutput | None:
        model_name = self._settings.orbit_planner_model or self._settings.orbit_default_model
        fb_model = self._settings.orbit_planner_fallback_model or self._settings.orbit_fallback_model
        system_msg = SystemMessage(
            content=(
                "Classify intent & topic. Intents: chat (casual/Q&A no tools), "
                "knowledge_rag (uploaded PDFs/docs), web_research (online search/compare), "
                "task_action (tasks/reminders/emails), content_creation (articles/reports), "
                "memory_recall (past chats/preferences), multi_step (combines 2+ categories)."
            )
        )
        human_msg = HumanMessage(content=text)

        try:
            out, _, _ = self._llm_factory.invoke_structured_with_fallback(
                _LLMClassificationOutput,
                [system_msg, human_msg],
                config=LLMConfig(
                    model=model_name,
                    temperature=0.0,
                    max_tokens=384,
                    reasoning_effort="low",
                ),
                fallback_model=fb_model,
            )
            return out
        except Exception as exc:
            logger.warning("LLM intent fallback failed: %s", exc)
            return None
