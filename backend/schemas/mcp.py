"""Pydantic schemas for Phase 10 Model Context Protocol (MCP) integration."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class MCPServerDescriptor(BaseModel):
    """Public metadata describing a registered ORBIT MCP server."""

    name: str
    description: str
    transport: Literal["stdio", "in_process"]
    enabled: bool = True
    allowed_tools: list[str] = Field(default_factory=list)
    mutating_tools: list[str] = Field(default_factory=list)


class MCPToolDescriptor(BaseModel):
    """Discovered MCP tool definition with JSON schema and permission metadata."""

    server_name: str
    tool_name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    permission: Literal["read", "write"] = "read"


class MCPCallRequest(BaseModel):
    """Validated request to invoke an MCP tool on a registered server."""

    server_name: str = Field(..., min_length=1, max_length=64)
    tool_name: str = Field(..., min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    approved: bool = Field(
        default=False,
        description="Explicit approval flag required when invoking mutating MCP tools if policy enforces confirmation.",
    )


class MCPCallResponse(BaseModel):
    """Structured response returned by ORBITMCPClient tool invocation."""

    server_name: str
    tool_name: str
    is_error: bool = False
    result: Any = None
    raw_text: str = ""
