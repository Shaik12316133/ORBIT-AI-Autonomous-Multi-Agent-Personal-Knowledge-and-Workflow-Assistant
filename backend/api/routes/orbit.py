"""Unified ORBIT MVP orchestrator API routes."""

from fastapi import APIRouter, Depends, Query

from backend.api.dependencies import get_mvp_orchestrator
from backend.graphs.mvp_orchestrator import OrbitMVPOrchestrator
from backend.memory.state_memory import UserMemoryProfile
from backend.schemas.orchestrator import (
    OrbitRunRequest,
    OrbitRunResponse,
    OrbitThreadStateResponse,
)

router = APIRouter(prefix="/api/v1/orbit", tags=["ORBIT MVP Orchestrator"])


@router.post("/run", response_model=OrbitRunResponse)
def run_orbit_mvp(
    request: OrbitRunRequest,
    orchestrator: OrbitMVPOrchestrator = Depends(get_mvp_orchestrator),
) -> OrbitRunResponse:
    """Execute the full ORBIT LangGraph pipeline with state memory and fallback resilience."""
    return orchestrator.run(request)


@router.get("/state/{session_id}", response_model=OrbitThreadStateResponse)
def inspect_orbit_thread_state(
    session_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    orchestrator: OrbitMVPOrchestrator = Depends(get_mvp_orchestrator),
) -> OrbitThreadStateResponse:
    """Inspect persisted LangGraph checkpoint state for a user:session thread."""
    return orchestrator.get_thread_state(user_id, session_id)


@router.get("/memory", response_model=UserMemoryProfile)
def inspect_orbit_user_memory(
    user_id: str = Query(..., min_length=1, max_length=128),
    orchestrator: OrbitMVPOrchestrator = Depends(get_mvp_orchestrator),
) -> UserMemoryProfile:
    """Inspect universal cross-thread memory stored for a user."""
    return orchestrator.get_user_memory(user_id)
