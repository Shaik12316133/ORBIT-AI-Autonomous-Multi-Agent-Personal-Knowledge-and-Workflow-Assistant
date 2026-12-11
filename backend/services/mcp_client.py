"""ORBIT Model Context Protocol (MCP) Client Integration Layer."""

import asyncio
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import jsonschema
from langchain_core.tools import StructuredTool
from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field, create_model

from backend.core.config import PROJECT_ROOT, Settings, get_settings
from backend.core.exceptions import (
    MCPConnectionError,
    MCPPermissionError,
    MCPToolValidationError,
    OrbitError,
)
from backend.core.logging import get_logger
from backend.rag.retrieval import RAGService
from backend.schemas.mcp import (
    MCPCallRequest,
    MCPCallResponse,
    MCPServerDescriptor,
    MCPToolDescriptor,
)
from backend.tools.action_tools import ActionStore
from backend.tools.base import ToolExecutionTracker, build_validated_tool
from mcp_servers.connectors_server import create_connectors_mcp_server
from mcp_servers.knowledge_server import create_knowledge_mcp_server
from mcp_servers.research_server import create_research_mcp_server
from mcp_servers.task_server import create_task_mcp_server

logger = get_logger("mcp_client")

_DANGEROUS_TOOL_RE = re.compile(
    r"(shell|bash|powershell|cmd|terminal|exec_command|run_command|filesystem|write_file|delete_file|eval|subprocess)",
    re.IGNORECASE,
)


def _run_async(coro: Any) -> Any:
    """Execute an async MCP coroutine safely whether or not an event loop is running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


def _schema_prop_to_type(prop_schema: dict[str, Any]) -> Any:
    """Map JSON Schema property definition to a Python type hint for Pydantic create_model."""
    if "anyOf" in prop_schema:
        variants = [v for v in prop_schema["anyOf"] if v.get("type") != "null"]
        if len(variants) == 1:
            return _schema_prop_to_type(variants[0]) | None
        return Any

    json_type = prop_schema.get("type")
    if json_type == "string":
        return str
    if json_type == "integer":
        return int
    if json_type == "number":
        return float
    if json_type == "boolean":
        return bool
    if json_type == "array":
        item_type = _schema_prop_to_type(prop_schema.get("items", {}))
        return list[item_type]  # type: ignore[valid-type]
    if json_type == "object":
        return dict[str, Any]
    return Any


def _pydantic_args_from_json_schema(
    tool_name: str,
    input_schema: dict[str, Any],
    *,
    injected_fields: set[str],
) -> type[BaseModel]:
    """Build a Pydantic args schema for a discovered MCP tool excluding server-injected fields."""
    props: dict[str, Any] = dict(input_schema.get("properties", {}))
    required = set(input_schema.get("required", []))
    fields: dict[str, Any] = {}

    for fname, pschema in props.items():
        if fname in injected_fields:
            continue
        py_type = _schema_prop_to_type(pschema)
        desc = str(pschema.get("description") or pschema.get("title") or fname)
        if fname in required and "default" not in pschema:
            fields[fname] = (py_type, Field(..., description=desc))
        else:
            default_val = pschema.get("default", None)
            fields[fname] = (py_type, Field(default=default_val, description=desc))

    safe_cls_name = f"MCPArgs_{re.sub(r'[^a-zA-Z0-9_]', '_', tool_name)}"
    return create_model(safe_cls_name, **fields)


@dataclass
class MCPServerSpec:
    """Registration entry for an external (stdio) or embedded (in-process) MCP server."""

    name: str
    description: str
    transport: Literal["stdio", "in_process"] = "stdio"
    command: str | None = None
    args: list[str] = field(default_factory=list)
    cwd: str | Path | None = None
    env: dict[str, str] | None = None
    in_process_server: MCPServer | None = None
    allowed_tools: set[str] = field(default_factory=set)
    mutating_tools: set[str] = field(default_factory=set)
    enabled: bool = True

    def to_descriptor(self) -> MCPServerDescriptor:
        return MCPServerDescriptor(
            name=self.name,
            description=self.description,
            transport=self.transport,
            enabled=self.enabled,
            allowed_tools=sorted(self.allowed_tools),
            mutating_tools=sorted(self.mutating_tools),
        )


class ORBITMCPClient:
    """MCP Client manager supporting tool discovery, schema validation, permissions, and LangChain adaptation."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        servers: dict[str, MCPServerSpec] | None = None,
        require_approval_for_mutations: bool | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._servers: dict[str, MCPServerSpec] = dict(servers or {})
        self._require_approval_for_mutations = (
            require_approval_for_mutations
            if require_approval_for_mutations is not None
            else self._settings.orbit_mcp_require_approval_for_mutations
        )
        self._tool_cache: dict[str, list[MCPToolDescriptor]] = {}

    @classmethod
    def create_default(
        cls,
        *,
        settings: Settings | None = None,
        rag_service: RAGService | None = None,
        action_store: ActionStore | None = None,
        connector_service: Any | None = None,
        transport: Literal["in_process", "stdio"] = "in_process",
        require_approval_for_mutations: bool | None = None,
    ) -> "ORBITMCPClient":
        """Create ORBIT's standard Knowledge, Research, and Task MCP registry."""
        resolved = settings or get_settings()
        client_env = {
            **os.environ,
            "ORBIT_CHROMA_DIR": resolved.orbit_chroma_dir,
            "ORBIT_CHROMA_COLLECTION": resolved.orbit_chroma_collection,
        }

        if transport == "in_process":
            knowledge_srv = create_knowledge_mcp_server(
                rag_service=rag_service, settings=resolved
            )
            research_srv = create_research_mcp_server(settings=resolved)
            task_srv = create_task_mcp_server(action_store=action_store)
            connectors_srv = create_connectors_mcp_server(
                connector_service=connector_service
            )
            specs = {
                "knowledge": MCPServerSpec(
                    name="knowledge",
                    description="User-isolated hybrid RAG & document metadata MCP server.",
                    transport="in_process",
                    in_process_server=knowledge_srv,
                    allowed_tools={
                        "search_documents",
                        "retrieve_document",
                        "get_document_metadata",
                    },
                    mutating_tools=set(),
                ),
                "research": MCPServerSpec(
                    name="research",
                    description="Tavily web search and SSRF-safe source extraction MCP server.",
                    transport="in_process",
                    in_process_server=research_srv,
                    allowed_tools={
                        "search_web",
                        "extract_page_content",
                        "compare_sources",
                    },
                    mutating_tools=set(),
                ),
                "task": MCPServerSpec(
                    name="task",
                    description="User-isolated structured task CRUD MCP server.",
                    transport="in_process",
                    in_process_server=task_srv,
                    allowed_tools={
                        "create_task",
                        "update_task",
                        "list_tasks",
                        "complete_task",
                    },
                    mutating_tools={"create_task", "update_task", "complete_task"},
                ),
                "connectors": MCPServerSpec(
                    name="connectors",
                    description="ChatGPT-style Gmail, Google Calendar, Google Drive, GitHub, and Notion connectors.",
                    transport="in_process",
                    in_process_server=connectors_srv,
                    allowed_tools={
                        "search_gmail_messages",
                        "read_gmail_message",
                        "send_gmail_message",
                        "list_calendar_events",
                        "create_calendar_event",
                        "search_drive_files",
                        "read_drive_file",
                        "search_github_repos",
                        "list_github_issues",
                        "read_github_file",
                        "create_github_issue",
                        "search_notion_pages",
                        "read_notion_page",
                        "create_notion_page",
                    },
                    mutating_tools={
                        "send_gmail_message",
                        "create_calendar_event",
                        "create_github_issue",
                        "create_notion_page",
                    },
                ),
            }
        else:
            py_exe = sys.executable
            specs = {
                "knowledge": MCPServerSpec(
                    name="knowledge",
                    description="User-isolated hybrid RAG & document metadata MCP server (stdio).",
                    transport="stdio",
                    command=py_exe,
                    args=["-m", "mcp_servers.knowledge_server"],
                    cwd=str(PROJECT_ROOT),
                    env=client_env,
                    allowed_tools={
                        "search_documents",
                        "retrieve_document",
                        "get_document_metadata",
                    },
                    mutating_tools=set(),
                ),
                "research": MCPServerSpec(
                    name="research",
                    description="Tavily web search and SSRF-safe source extraction MCP server (stdio).",
                    transport="stdio",
                    command=py_exe,
                    args=["-m", "mcp_servers.research_server"],
                    cwd=str(PROJECT_ROOT),
                    env=client_env,
                    allowed_tools={
                        "search_web",
                        "extract_page_content",
                        "compare_sources",
                    },
                    mutating_tools=set(),
                ),
                "task": MCPServerSpec(
                    name="task",
                    description="User-isolated structured task CRUD MCP server (stdio).",
                    transport="stdio",
                    command=py_exe,
                    args=["-m", "mcp_servers.task_server"],
                    cwd=str(PROJECT_ROOT),
                    env=client_env,
                    allowed_tools={
                        "create_task",
                        "update_task",
                        "list_tasks",
                        "complete_task",
                    },
                    mutating_tools={"create_task", "update_task", "complete_task"},
                ),
                "connectors": MCPServerSpec(
                    name="connectors",
                    description="ChatGPT-style Gmail, Google Calendar, Google Drive, GitHub, and Notion connectors.",
                    transport="in_process",
                    in_process_server=connectors_srv,
                    allowed_tools={
                        "search_gmail_messages",
                        "read_gmail_message",
                        "send_gmail_message",
                        "list_calendar_events",
                        "create_calendar_event",
                        "search_drive_files",
                        "read_drive_file",
                        "search_github_repos",
                        "list_github_issues",
                        "read_github_file",
                        "create_github_issue",
                        "search_notion_pages",
                        "read_notion_page",
                        "create_notion_page",
                    },
                    mutating_tools={
                        "send_gmail_message",
                        "create_calendar_event",
                        "create_github_issue",
                        "create_notion_page",
                    },
                ),
            }

        return cls(
            settings=resolved,
            servers=specs,
            require_approval_for_mutations=require_approval_for_mutations,
        )

    def register_server(self, spec: MCPServerSpec) -> None:
        """Register or replace an MCP server configuration."""
        self._servers[spec.name] = spec
        self._tool_cache.pop(spec.name, None)

    def list_servers(self) -> list[MCPServerDescriptor]:
        """List all registered MCP servers."""
        return [spec.to_descriptor() for spec in self._servers.values()]

    def _get_spec(self, server_name: str) -> MCPServerSpec:
        spec = self._servers.get(server_name)
        if spec is None:
            raise MCPConnectionError(
                server_name,
                f"Unknown MCP server. Available: {sorted(self._servers.keys())}",
            )
        if not spec.enabled:
            raise MCPPermissionError(f"MCP server '{server_name}' is currently disabled.")
        return spec

    def _build_client_target(self, spec: MCPServerSpec) -> MCPServer | StdioServerParameters:
        if spec.transport == "in_process":
            if spec.in_process_server is None:
                raise MCPConnectionError(
                    spec.name, "in_process transport requires an MCPServer instance."
                )
            return spec.in_process_server
        if not spec.command:
            raise MCPConnectionError(
                spec.name, "stdio transport requires a server command."
            )
        return StdioServerParameters(
            command=spec.command,
            args=list(spec.args),
            cwd=spec.cwd or str(PROJECT_ROOT),
            env=spec.env,
        )

    async def _discover_tools_async(self, server_name: str) -> list[MCPToolDescriptor]:
        spec = self._get_spec(server_name)
        target = self._build_client_target(spec)
        timeout = float(self._settings.orbit_mcp_timeout_seconds)

        try:
            async with asyncio.timeout(timeout):
                async with Client(target, read_timeout_seconds=timeout) as client:
                    listed = await client.list_tools(cache_mode="bypass")
        except TimeoutError as exc:
            raise MCPConnectionError(
                server_name, f"Timed out discovering tools after {timeout:.1f}s."
            ) from exc
        except OrbitError:
            raise
        except Exception as exc:
            raise MCPConnectionError(server_name, str(exc)) from exc

        descriptors: list[MCPToolDescriptor] = []
        for tool in listed.tools:
            if spec.allowed_tools and tool.name not in spec.allowed_tools:
                continue
            if _DANGEROUS_TOOL_RE.search(tool.name):
                logger.warning("Skipped unsafe MCP tool name: %s", tool.name)
                continue
            perm: Literal["read", "write"] = (
                "write" if tool.name in spec.mutating_tools else "read"
            )
            raw_schema = getattr(tool, "input_schema", None)
            if raw_schema is None:
                raw_schema = getattr(tool, "inputSchema", None)
            descriptors.append(
                MCPToolDescriptor(
                    server_name=server_name,
                    tool_name=tool.name,
                    description=tool.description or "",
                    input_schema=dict(raw_schema or {}),
                    permission=perm,
                )
            )
        self._tool_cache[server_name] = descriptors
        return descriptors

    def discover_tools(
        self, server_name: str | None = None, *, refresh: bool = False
    ) -> list[MCPToolDescriptor]:
        """Discover allowed MCP tools from one or all enabled servers."""
        if server_name is not None:
            if not refresh and server_name in self._tool_cache:
                return list(self._tool_cache[server_name])
            return _run_async(self._discover_tools_async(server_name))

        all_tools: list[MCPToolDescriptor] = []
        for name, spec in self._servers.items():
            if spec.enabled:
                all_tools.extend(self.discover_tools(name, refresh=refresh))
        return all_tools

    @staticmethod
    def _check_argument_safety(value: Any, path: str = "arguments") -> None:
        """Block null bytes and filesystem path traversal sequences across nested arguments."""
        if isinstance(value, str):
            if "\x00" in value:
                raise MCPToolValidationError(f"Null byte forbidden in '{path}'.")
            if "../" in value or "..\\" in value:
                raise MCPToolValidationError(
                    f"Path traversal sequence forbidden in '{path}'."
                )
        elif isinstance(value, dict):
            for k, v in value.items():
                ORBITMCPClient._check_argument_safety(v, f"{path}.{k}")
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                ORBITMCPClient._check_argument_safety(item, f"{path}[{idx}]")

    def _validate_call_permissions_and_args(
        self,
        spec: MCPServerSpec,
        request: MCPCallRequest,
    ) -> None:
        if _DANGEROUS_TOOL_RE.search(request.tool_name):
            raise MCPPermissionError(
                f"Execution of dangerous/unrestricted tool '{request.tool_name}' is forbidden."
            )
        if spec.allowed_tools and request.tool_name not in spec.allowed_tools:
            raise MCPPermissionError(
                f"Tool '{request.tool_name}' is not allowed on MCP server '{spec.name}'."
            )
        if (
            request.tool_name in spec.mutating_tools
            and self._require_approval_for_mutations
            and not request.approved
        ):
            raise MCPPermissionError(
                f"Mutating MCP tool '{spec.name}.{request.tool_name}' requires approved=True."
            )

        self._check_argument_safety(request.arguments)

        # Ensure schema is loaded for strict JSON Schema argument validation
        tools = self.discover_tools(spec.name, refresh=False)
        tool_map = {t.tool_name: t for t in tools}
        descriptor = tool_map.get(request.tool_name)
        if descriptor is None:
            raise MCPPermissionError(
                f"Tool '{request.tool_name}' was not discovered on server '{spec.name}'."
            )
        if descriptor.input_schema:
            try:
                jsonschema.validate(
                    instance=request.arguments,
                    schema=descriptor.input_schema,
                )
            except jsonschema.ValidationError as exc:
                raise MCPToolValidationError(
                    f"Invalid arguments for '{spec.name}.{request.tool_name}': {exc.message}"
                ) from exc

    async def _call_tool_async(self, request: MCPCallRequest) -> MCPCallResponse:
        spec = self._get_spec(request.server_name)
        self._validate_call_permissions_and_args(spec, request)
        target = self._build_client_target(spec)
        timeout = float(self._settings.orbit_mcp_timeout_seconds)

        try:
            async with asyncio.timeout(timeout):
                async with Client(target, read_timeout_seconds=timeout) as client:
                    res = await client.call_tool(
                        name=request.tool_name,
                        arguments=request.arguments,
                        read_timeout_seconds=timeout,
                    )
        except TimeoutError as exc:
            raise MCPConnectionError(
                request.server_name,
                f"MCP tool '{request.tool_name}' timed out after {timeout:.1f}s.",
            ) from exc
        except OrbitError:
            raise
        except Exception as exc:
            raise MCPConnectionError(request.server_name, str(exc)) from exc

        text_parts: list[str] = []
        for block in getattr(res, "content", []) or []:
            text_val = getattr(block, "text", None)
            if isinstance(text_val, str):
                text_parts.append(text_val)
        raw_text = "\n".join(text_parts).strip()

        parsed: Any = getattr(res, "structured_content", None)
        if parsed is None:
            parsed = getattr(res, "structuredContent", None)
        if parsed is None and raw_text:
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                parsed = raw_text

        is_error_attr = getattr(res, "is_error", None)
        if is_error_attr is None:
            is_error_attr = getattr(res, "isError", False)
        is_error = bool(is_error_attr)
        if is_error:
            logger.warning(
                "MCP tool error server=%s tool=%s msg=%s",
                request.server_name,
                request.tool_name,
                raw_text[:300],
            )
        else:
            logger.info(
                "MCP tool succeeded server=%s tool=%s",
                request.server_name,
                request.tool_name,
            )

        return MCPCallResponse(
            server_name=request.server_name,
            tool_name=request.tool_name,
            is_error=is_error,
            result=parsed,
            raw_text=raw_text,
        )

    def call_tool(self, request: MCPCallRequest) -> MCPCallResponse:
        """Validate, authorize, and invoke an MCP tool synchronously."""
        return _run_async(self._call_tool_async(request))

    def build_langchain_tools(
        self,
        server_names: list[str],
        *,
        user_id: str,
        tracker: ToolExecutionTracker | None = None,
        approved_mutations: bool = False,
    ) -> list[StructuredTool]:
        """Adapt discovered MCP server tools into user-scoped LangChain StructuredTools."""
        lc_tools: list[StructuredTool] = []
        for s_name in server_names:
            discovered = self.discover_tools(s_name, refresh=False)
            for desc in discovered:
                props = desc.input_schema.get("properties", {})
                expects_user_id = "user_id" in props
                args_model = _pydantic_args_from_json_schema(
                    desc.tool_name,
                    desc.input_schema,
                    injected_fields={"user_id"} if expects_user_id else set(),
                )

                def _make_caller(
                    srv: str, t_name: str, inject_uid: bool
                ):
                    def _caller(**kwargs: Any) -> Any:
                        call_args = dict(kwargs)
                        if inject_uid:
                            call_args["user_id"] = user_id
                        resp = self.call_tool(
                            MCPCallRequest(
                                server_name=srv,
                                tool_name=t_name,
                                arguments=call_args,
                                approved=approved_mutations,
                            )
                        )
                        if resp.is_error:
                            raise RuntimeError(
                                resp.raw_text or f"MCP tool '{srv}.{t_name}' failed."
                            )
                        return resp.result

                    return _caller

                lc_tools.append(
                    build_validated_tool(
                        name=desc.tool_name,
                        description=f"[MCP:{s_name}] {desc.description}",
                        args_schema=args_model,
                        func=_make_caller(s_name, desc.tool_name, expects_user_id),
                        tracker=tracker,
                    )
                )
        return lc_tools
