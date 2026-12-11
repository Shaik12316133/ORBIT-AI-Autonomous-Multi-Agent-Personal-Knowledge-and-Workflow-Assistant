"""Tests for sentiment, NLI intent/topic classifiers, and structured task planner."""

import pytest

from backend.classifiers.intent import IntentAndTopicClassifier
from backend.classifiers.sentiment import SentimentClassifier
from backend.classifiers.task_planner import StructuredTaskPlanner
from backend.core.config import get_settings
from backend.core.exceptions import ClassificationError
from backend.schemas.planning import AnalyzeInputRequest, TaskPlan
from backend.services.input_processor import InputProcessingService


def test_sentiment_classifier_separates_polarity_and_urgency() -> None:
    clf = SentimentClassifier(settings=get_settings())

    pos = clf.classify("I absolutely loved the new search feature, thank you!")
    assert pos.sentiment == "positive"
    assert pos.confidence > 0.4

    neg = clf.classify("This broken invoice tool is frustrating and urgent, fix it ASAP!")
    assert neg.sentiment == "negative"
    assert neg.urgency == "high"

    with pytest.raises(ClassificationError):
        clf.classify("   ")


def test_sentiment_classifier_llm_fallback_on_low_confidence() -> None:
    # Force fallback via strict confidence threshold (0.99)
    strict_settings = get_settings().model_copy(
        update={"orbit_sentiment_confidence_threshold": 0.99}
    )
    clf = SentimentClassifier(settings=strict_settings)
    res = clf.classify("The report is due tomorrow at 5 PM.")
    assert res.strategy == "llm_prompt_fallback"
    assert res.sentiment in {"positive", "negative", "neutral"}


def test_intent_classifier_nli_and_hybrid_fallback() -> None:
    clf = IntentAndTopicClassifier(settings=get_settings())

    research = clf.classify(
        "Search the web for the latest AI agent frameworks and compare their features."
    )
    assert research.intent in {"web_research", "multi_step"}
    assert research.topic in {"technology", "research"}
    assert 0.0 <= research.confidence <= 1.0

    # Force hybrid LLM prompt fallback with high threshold
    strict_settings = get_settings().model_copy(
        update={"orbit_intent_confidence_threshold": 0.99}
    )
    hybrid_clf = IntentAndTopicClassifier(settings=strict_settings)
    hybrid_res = hybrid_clf.classify(
        "According to the PDF documents I uploaded, what are the project requirements?"
    )
    assert hybrid_res.used_fallback is True
    assert hybrid_res.strategy == "hybrid"
    assert hybrid_res.intent == "knowledge_rag"


def test_structured_task_planner_extracts_dates_and_approval() -> None:
    service = InputProcessingService(settings=get_settings())
    analysis = service.analyze_and_plan(
        AnalyzeInputRequest(
            text="Remind me to follow up with the hotel tomorrow and prepare an email requesting a revised quotation.",
            reference_date="2026-12-10",
        )
    )

    plan = analysis.plan
    assert isinstance(plan, TaskPlan)
    assert len(plan.subtasks) >= 1
    assert plan.requires_approval is True
    assert "action_agent" in plan.recommended_agents
    assert len(plan.tasks) >= 1
    assert any(t.due_date == "2026-12-11" for t in plan.tasks)
    assert any(t.requires_approval for t in plan.tasks)
