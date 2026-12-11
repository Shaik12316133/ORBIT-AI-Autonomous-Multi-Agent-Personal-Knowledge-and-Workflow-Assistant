"""Dedicated sentiment and urgency classifier (strictly separate from intent/topic)."""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from backend.classifiers.hf_pipelines import get_hf_pipeline
from backend.core.config import Settings, get_settings
from backend.core.exceptions import ClassificationError
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.logging import get_logger
from backend.schemas.planning import SentimentLabel, SentimentResult, UrgencyLabel

logger = get_logger("sentiment_classifier")

_SENTIMENT_HYPOTHESIS_MAP: dict[str, SentimentLabel] = {
    "positive emotion or satisfaction": "positive",
    "negative emotion, frustration, or complaint": "negative",
    "neutral, factual, or matter-of-fact tone": "neutral",
}


class _LLMSentimentOutput(BaseModel):
    sentiment: SentimentLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    urgency: UrgencyLabel


class SentimentClassifier:
    """Classifies user sentiment polarity and urgency via BERT/NLI + Groq fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)

    def classify(self, text: str) -> SentimentResult:
        """Analyze sentiment polarity and urgency of user text."""
        cleaned = text.strip()
        if not cleaned:
            raise ClassificationError("Input text for sentiment analysis cannot be empty.")

        hf_token = (
            self._settings.hf_token.get_secret_value()
            if self._settings.hf_token
            else None
        )

        if self._settings.orbit_sentiment_strategy == "sequence_classification":
            result = self._classify_via_sequence_pipeline(cleaned, hf_token)
        else:
            result = self._classify_via_nli_pipeline(cleaned, hf_token)

        if result.confidence < self._settings.orbit_sentiment_confidence_threshold:
            logger.info(
                "Sentiment confidence %.3f below threshold %.3f; invoking LLM fallback",
                result.confidence,
                self._settings.orbit_sentiment_confidence_threshold,
            )
            return self._classify_via_llm_fallback(cleaned, base_scores=result.scores)

        return result

    def _classify_via_nli_pipeline(
        self, text: str, hf_token: str | None
    ) -> SentimentResult:
        clf = get_hf_pipeline(
            "zero-shot-classification",
            self._settings.orbit_sentiment_model,
            hf_token=hf_token,
        )
        candidate_phrases = list(_SENTIMENT_HYPOTHESIS_MAP.keys())
        raw = clf(
            text,
            candidate_labels=candidate_phrases,
            hypothesis_template="The tone of this message expresses {}.",
            multi_label=False,
        )
        scores: dict[str, float] = {}
        for phrase, score in zip(raw["labels"], raw["scores"], strict=True):
            canonical = _SENTIMENT_HYPOTHESIS_MAP[phrase]
            scores[canonical] = round(float(score), 4)

        top_label: SentimentLabel = max(scores, key=lambda k: scores[k])  # type: ignore[assignment]
        top_score = scores[top_label]
        urgency = self._infer_urgency(text, top_label)

        return SentimentResult(
            sentiment=top_label,
            confidence=top_score,
            scores=scores,
            urgency=urgency,
            strategy="hf_nli_pipeline",
        )

    def _classify_via_sequence_pipeline(
        self, text: str, hf_token: str | None
    ) -> SentimentResult:
        clf = get_hf_pipeline(
            "sentiment-analysis",
            self._settings.orbit_sentiment_model,
            hf_token=hf_token,
        )
        raw_list = clf(text, top_k=None)
        if isinstance(raw_list, dict):
            raw_list = [raw_list]

        scores: dict[str, float] = {}
        for item in raw_list:
            label_norm = str(item["label"]).lower()
            if "pos" in label_norm:
                scores["positive"] = round(float(item["score"]), 4)
            elif "neg" in label_norm:
                scores["negative"] = round(float(item["score"]), 4)
            else:
                scores["neutral"] = round(float(item["score"]), 4)

        top_label: SentimentLabel = max(scores, key=lambda k: scores[k])  # type: ignore[assignment]
        top_score = scores[top_label]
        # Binary SST-2 style models with mid-range probability map cleanly to neutral
        if "neutral" not in scores and top_score < 0.65:
            top_label = "neutral"

        return SentimentResult(
            sentiment=top_label,
            confidence=top_score,
            scores=scores,
            urgency=self._infer_urgency(text, top_label),
            strategy="hf_sequence_pipeline",
        )

    def _classify_via_llm_fallback(
        self, text: str, *, base_scores: dict[str, float]
    ) -> SentimentResult:
        model_name = self._settings.orbit_planner_model or self._settings.orbit_default_model
        fb_model = self._settings.orbit_planner_fallback_model or self._settings.orbit_fallback_model
        try:
            out, _, _ = self._llm_factory.invoke_structured_with_fallback(
                _LLMSentimentOutput,
                [
                    SystemMessage(
                        content=(
                            "Classify the sentiment (positive, negative, neutral) "
                            "and urgency (low, medium, high) of the user's message."
                        )
                    ),
                    HumanMessage(content=text),
                ],
                config=LLMConfig(model=model_name, temperature=0.0, max_tokens=512),
                fallback_model=fb_model,
            )
            return SentimentResult(
                sentiment=out.sentiment,
                confidence=round(float(out.confidence), 4),
                scores=base_scores,
                urgency=out.urgency,
                strategy="llm_prompt_fallback",
            )
        except Exception as exc:
            logger.warning("LLM sentiment fallback failed: %s", exc)
            top_label: SentimentLabel = (
                max(base_scores, key=lambda k: base_scores[k])  # type: ignore[assignment]
                if base_scores
                else "neutral"
            )
            return SentimentResult(
                sentiment=top_label,
                confidence=base_scores.get(top_label, 0.5),
                scores=base_scores,
                urgency=self._infer_urgency(text, top_label),
                strategy="hf_nli_pipeline",
            )

    @staticmethod
    def _infer_urgency(text: str, sentiment: Literal["positive", "negative", "neutral"]) -> UrgencyLabel:
        lowered = text.lower()
        high_markers = ("urgent", "asap", "immediately", "emergency", "critical", "right now")
        medium_markers = ("tomorrow", "soon", "deadline", "today", "reminder", "follow up")
        if any(m in lowered for m in high_markers):
            return "high"
        if any(m in lowered for m in medium_markers) or sentiment == "negative":
            return "medium"
        return "low"
