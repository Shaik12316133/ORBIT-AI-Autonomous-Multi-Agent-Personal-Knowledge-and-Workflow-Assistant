"""Pydantic schemas for ChatGPT-style external service Connectors."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ConnectorId = Literal["gmail", "google_calendar", "google_drive", "github", "notion"]


class ConnectorFieldSpec(BaseModel):
    """Metadata describing a single credential or configuration field for a connector."""

    key: str
    label: str
    is_secret: bool = False
    required: bool = True
    placeholder: str = ""
    help_text: str = ""


class ConnectorSummary(BaseModel):
    """Public, secret-masked view of a user's connector status and capabilities."""

    connector_id: ConnectorId
    name: str
    description: str
    category: str
    enabled: bool = False
    configured: bool = False
    fields: list[ConnectorFieldSpec] = Field(default_factory=list)
    masked_values: dict[str, str] = Field(default_factory=dict)
    read_tools: list[str] = Field(default_factory=list)
    write_tools: list[str] = Field(default_factory=list)
    setup_hint: str = ""
    updated_at: datetime | None = None


class ConnectorConnectRequest(BaseModel):
    """Save credentials/configuration for a connector and optionally verify live connection."""

    user_id: str = Field(..., min_length=1, max_length=128)
    values: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    verify: bool = True


class ConnectorToggleRequest(BaseModel):
    """Enable or disable an already configured connector."""

    user_id: str = Field(..., min_length=1, max_length=128)
    enabled: bool


class ConnectorTestResult(BaseModel):
    """Result from running a live API/IMAP verification check on a connector."""

    connector_id: ConnectorId
    ok: bool
    message: str
    account_label: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
