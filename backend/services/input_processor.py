"""End-to-end Phase 3 input processing: sentiment -> intent/topic -> structured TaskPlan."""

from datetime import date

from backend.classifiers.intent import IntentAndTopicClassifier
from backend.classifiers.sentiment import SentimentClassifier
from backend.classifiers.task_planner import StructuredTaskPlanner
from backend.core.config import Settings, get_settings
from backend.core.llm_factory import LLMFactory
from backend.core.logging import get_logger
from backend.schemas.planning import (
    AnalyzeInputRequest,
    InputAnalysisResponse,
    IntentResult,
    SentimentResult,
)

logger = get_logger("input_processor")


class InputProcessingService:
    """Coordinates sentiment analysis, NLI intent/topic classification, and planning."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
        sentiment_classifier: SentimentClassifier | None = None,
        intent_classifier: IntentAndTopicClassifier | None = None,
        task_planner: StructuredTaskPlanner | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._sentiment = sentiment_classifier or SentimentClassifier(
            self._settings, self._llm_factory
        )
        self._intent = intent_classifier or IntentAndTopicClassifier(
            self._settings, self._llm_factory
        )
        self._planner = task_planner or StructuredTaskPlanner(
            self._settings, self._llm_factory
        )

    def analyze_sentiment(self, text: str) -> SentimentResult:
        """Run standalone sentiment and urgency classification."""
        return self._sentiment.classify(text)

    def classify_intent_and_topic(self, text: str) -> IntentResult:
        """Run standalone NLI zero-shot intent and topic classification."""
        return self._intent.classify(text)

    def analyze_and_plan(self, request: AnalyzeInputRequest) -> InputAnalysisResponse:
        """Run full Phase 3 analysis pipeline and produce a validated TaskPlan."""
        ref_date = request.reference_date or date.today().isoformat()
        sentiment_res = self._sentiment.classify(request.text)
        intent_res = self._intent.classify(request.text)
        plan = self._planner.build_plan(
            request.text,
            sentiment=sentiment_res,
            classification=intent_res,
            reference_date=ref_date,
        )
        logger.info(
            "Analyzed input intent=%s topic=%s sentiment=%s fallback=%s tasks=%d",
            plan.intent,
            plan.topic,
            plan.sentiment,
            intent_res.used_fallback,
            len(plan.tasks),
        )
        return InputAnalysisResponse(
            raw_input=request.text,
            reference_date=ref_date,
            sentiment=sentiment_res,
            classification=intent_res,
            plan=plan,
        )
