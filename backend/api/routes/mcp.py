"""FastAPI routes for Phase 10 Model Context Protocol (MCP) inspection and execution."""

from fastapi import APIRouter, Depends, Query

from backend.api.dependencies import get_mcp_client
from backend.schemas.mcp import (
    MCPCallRequest,
    MCPCallResponse,
    MCPServerDescriptor,
    MCPToolDescriptor,
)
from backend.services.mcp_client import ORBITMCPClient

router = APIRouter(prefix="/api/v1/mcp", tags=["Model Context Protocol"])


@router.get("/servers", response_model=list[MCPServerDescriptor])
def list_mcp_servers(
    mcp_client: ORBITMCPClient = Depends(get_mcp_client),
) -> list[MCPServerDescriptor]:
    """List all registered ORBIT MCP servers and their tool allowlists."""
    return mcp_client.list_servers()


@router.get("/tools", response_model=list[MCPToolDescriptor])
def discover_mcp_tools(
    server_name: str | None = Query(default=None),
    refresh: bool = Query(default=False),
    mcp_client: ORBITMCPClient = Depends(get_mcp_client),
) -> list[MCPToolDescriptor]:
    """Discover available tools across registered ORBIT MCP servers."""
    return mcp_client.discover_tools(server_name=server_name, refresh=refresh)


@router.post("/call", response_model=MCPCallResponse)
def invoke_mcp_tool(
    request: MCPCallRequest,
    mcp_client: ORBITMCPClient = Depends(get_mcp_client),
) -> MCPCallResponse:
    """Validate permissions/arguments and execute an MCP tool."""
    return mcp_client.call_tool(request)
