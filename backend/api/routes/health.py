"""Health-check endpoints for ORBIT AI."""

from fastapi import APIRouter, Depends

from backend.api.dependencies import get_app_settings, get_llm_factory
from backend.core.config import Settings
from backend.core.llm_factory import LLMFactory
from backend.schemas.chat import HealthResponse, ProviderReadiness

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: Settings = Depends(get_app_settings),
    llm_factory: LLMFactory = Depends(get_llm_factory),
) -> HealthResponse:
    """Return application health and active LLM provider readiness."""
    readiness_raw = llm_factory.check_provider_readiness()
    readiness = ProviderReadiness(**readiness_raw)
    return HealthResponse(
        status="ok" if readiness.configured else "degraded",
        app_name=settings.orbit_app_name,
        version=settings.orbit_app_version,
        environment=settings.orbit_env,
        active_provider=readiness,
    )
