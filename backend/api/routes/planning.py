"""API routes for sentiment analysis, intent/topic classification, and task planning."""

from fastapi import APIRouter, Depends

from backend.api.dependencies import get_input_processing_service
from backend.schemas.planning import (
    AnalyzeInputRequest,
    InputAnalysisResponse,
    IntentResult,
    SentimentResult,
)
from backend.services.input_processor import InputProcessingService

router = APIRouter(prefix="/api/v1/planning", tags=["Classification & Planning"])


@router.post("/sentiment", response_model=SentimentResult)
def classify_sentiment(
    request: AnalyzeInputRequest,
    service: InputProcessingService = Depends(get_input_processing_service),
) -> SentimentResult:
    """Classify sentiment polarity and urgency separately from intent."""
    return service.analyze_sentiment(request.text)


@router.post("/classify", response_model=IntentResult)
def classify_intent(
    request: AnalyzeInputRequest,
    service: InputProcessingService = Depends(get_input_processing_service),
) -> IntentResult:
    """Classify primary intent and domain topic using NLI + confidence fallback."""
    return service.classify_intent_and_topic(request.text)


@router.post("/analyze", response_model=InputAnalysisResponse)
def analyze_and_plan(
    request: AnalyzeInputRequest,
    service: InputProcessingService = Depends(get_input_processing_service),
) -> InputAnalysisResponse:
    """Run sentiment, intent/topic classification, entity extraction, and TaskPlan generation."""
    return service.analyze_and_plan(request)
