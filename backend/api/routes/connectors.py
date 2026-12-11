"""FastAPI routes for ChatGPT-style external service Connectors."""

from typing import Any

from fastapi import APIRouter, Depends, Query

from backend.api.dependencies import get_connector_service
from backend.connectors.service import ConnectorService
from backend.schemas.connectors import (
    ConnectorConnectRequest,
    ConnectorId,
    ConnectorSummary,
    ConnectorTestResult,
    ConnectorToggleRequest,
)

router = APIRouter(prefix="/api/v1/connectors", tags=["Connectors"])


@router.get("", response_model=list[ConnectorSummary])
def list_connectors(
    user_id: str = Query(..., min_length=1, max_length=128),
    service: ConnectorService = Depends(get_connector_service),
) -> list[ConnectorSummary]:
    """List all supported ORBIT service connectors with masked credential status."""
    return service.list_connectors(user_id)


@router.post("/{connector_id}/connect")
def connect_service(
    connector_id: ConnectorId,
    request: ConnectorConnectRequest,
    service: ConnectorService = Depends(get_connector_service),
) -> dict[str, Any]:
    """Save credentials/settings for a connector and optionally run a live verification check."""
    summary, test_result = service.connect(
        user_id=request.user_id,
        connector_id=connector_id,
        request=request,
    )
    return {
        "connector": summary.model_dump(mode="json"),
        "test": test_result.model_dump(mode="json") if test_result else None,
    }


@router.post("/{connector_id}/toggle", response_model=ConnectorSummary)
def toggle_connector(
    connector_id: ConnectorId,
    request: ConnectorToggleRequest,
    service: ConnectorService = Depends(get_connector_service),
) -> ConnectorSummary:
    """Enable or disable a configured connector for the user."""
    return service.toggle(
        user_id=request.user_id,
        connector_id=connector_id,
        enabled=request.enabled,
    )


@router.post("/{connector_id}/test", response_model=ConnectorTestResult)
def test_connector(
    connector_id: ConnectorId,
    user_id: str = Query(..., min_length=1, max_length=128),
    service: ConnectorService = Depends(get_connector_service),
) -> ConnectorTestResult:
    """Run a live connectivity test against the external service."""
    return service.test_connector(user_id=user_id, connector_id=connector_id)


@router.delete("/{connector_id}")
def disconnect_service(
    connector_id: ConnectorId,
    user_id: str = Query(..., min_length=1, max_length=128),
    service: ConnectorService = Depends(get_connector_service),
) -> dict[str, bool]:
    """Disconnect a service and remove stored credentials."""
    removed = service.disconnect(user_id=user_id, connector_id=connector_id)
    return {"disconnected": removed}
