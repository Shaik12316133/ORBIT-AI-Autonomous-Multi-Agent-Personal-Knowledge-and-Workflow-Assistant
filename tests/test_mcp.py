"""Phase 10 tests: Official MCP Knowledge, Research, and Task servers, client, safety, and agents."""

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.agents.action_agent import ActionAgent
from backend.core.config import PROJECT_ROOT, get_settings
from backend.core.exceptions import (
    MCPConnectionError,
    MCPPermissionError,
    MCPToolValidationError,
)
from backend.main import create_app
from backend.rag.embeddings import EmbeddingService
from backend.rag.retrieval import RAGService
from backend.rag.vectorstore import KnowledgeVectorStore
from backend.schemas.agents import AgentRunRequest
from backend.schemas.mcp import MCPCallRequest
from backend.schemas.rag import IngestTextRequest
from backend.services.mcp_client import MCPServerSpec, ORBITMCPClient
from backend.tools.action_tools import ActionStore


def test_mcp_stdio_subprocesses_discovery_and_execution(tmp_path: Path) -> None:
    """Verify real out-of-process stdio JSON-RPC communication with Knowledge, Research, and Task MCP servers."""
    settings = get_settings()
    chroma_dir = tmp_path / "mcp_chroma"
    collection = "mcp_test_col"
    task_store_json = tmp_path / "mcp_tasks.json"

    emb = EmbeddingService(settings)
    vs = KnowledgeVectorStore(
        persist_directory=chroma_dir,
        collection_name=collection,
        embedding_service=emb,
        settings=settings,
    )
    rag = RAGService(settings=settings, embedding_service=emb, vectorstore=vs)
    ingested = rag.ingest_text(
        IngestTextRequest(
            user_id="mcp_user_1",
            filename="mcp_spec.md",
            content=(
                "ORBIT MCP Architecture Spec: KnowledgeServer exposes search_documents, "
                "retrieve_document, and get_document_metadata with user_id isolation."
            ),
        )
    )
    doc_id = ingested.document.doc_id

    env = {
        **os.environ,
        "ORBIT_CHROMA_DIR": str(chroma_dir),
        "ORBIT_CHROMA_COLLECTION": collection,
        "ORBIT_MCP_TASK_STORE_PATH": str(task_store_json),
    }
    py_exe = sys.executable

    client = ORBITMCPClient(
        settings=settings,
        servers={
            "knowledge": MCPServerSpec(
                name="knowledge",
                description="Stdio Knowledge MCP Server",
                transport="stdio",
                command=py_exe,
                args=["-m", "mcp_servers.knowledge_server"],
                cwd=str(PROJECT_ROOT),
                env=env,
                allowed_tools={
                    "search_documents",
                    "retrieve_document",
                    "get_document_metadata",
                },
            ),
            "research": MCPServerSpec(
                name="research",
                description="Stdio Research MCP Server",
                transport="stdio",
                command=py_exe,
                args=["-m", "mcp_servers.research_server"],
                cwd=str(PROJECT_ROOT),
                env=env,
                allowed_tools={
                    "search_web",
                    "extract_page_content",
                    "compare_sources",
                },
            ),
            "task": MCPServerSpec(
                name="task",
                description="Stdio Task MCP Server",
                transport="stdio",
                command=py_exe,
                args=["-m", "mcp_servers.task_server"],
                cwd=str(PROJECT_ROOT),
                env=env,
                allowed_tools={
                    "create_task",
                    "update_task",
                    "list_tasks",
                    "complete_task",
                },
                mutating_tools={"create_task", "update_task", "complete_task"},
            ),
        },
        require_approval_for_mutations=False,
    )

    # 1. Discovery across all 3 stdio servers
    tools = client.discover_tools()
    by_server: dict[str, set[str]] = {}
    for t in tools:
        by_server.setdefault(t.server_name, set()).add(t.tool_name)

    assert by_server["knowledge"] == {
        "search_documents",
        "retrieve_document",
        "get_document_metadata",
    }
    assert by_server["research"] == {
        "search_web",
        "extract_page_content",
        "compare_sources",
    }
    assert by_server["task"] == {
        "create_task",
        "update_task",
        "list_tasks",
        "complete_task",
    }

    # 2. Knowledge MCP Server stdio calls + user isolation
    meta_resp = client.call_tool(
        MCPCallRequest(
            server_name="knowledge",
            tool_name="get_document_metadata",
            arguments={"user_id": "mcp_user_1", "doc_id": doc_id},
        )
    )
    assert meta_resp.is_error is False
    assert meta_resp.result["document"]["filename"] == "mcp_spec.md"

    search_resp = client.call_tool(
        MCPCallRequest(
            server_name="knowledge",
            tool_name="search_documents",
            arguments={"user_id": "mcp_user_1", "query": "What does KnowledgeServer expose?", "top_k": 2},
        )
    )
    assert search_resp.result["count"] >= 1

    retrieved_doc = client.call_tool(
        MCPCallRequest(
            server_name="knowledge",
            tool_name="retrieve_document",
            arguments={"user_id": "mcp_user_1", "doc_id": doc_id},
        )
    )
    assert retrieved_doc.result["chunk_count"] >= 1

    cross_user = client.call_tool(
        MCPCallRequest(
            server_name="knowledge",
            tool_name="retrieve_document",
            arguments={"user_id": "other_user", "doc_id": doc_id},
        )
    )
    assert cross_user.is_error is True

    # 3. Task MCP Server stdio CRUD + persistence across separate stdio spawns
    created = client.call_tool(
        MCPCallRequest(
            server_name="task",
            tool_name="create_task",
            arguments={
                "user_id": "mcp_user_1",
                "title": "Verify MCP stdio transport",
                "priority": "high",
                "due_date": "2026-12-11",
            },
        )
    )
    assert created.is_error is False
    task_id = created.result["task"]["task_id"]

    completed = client.call_tool(
        MCPCallRequest(
            server_name="task",
            tool_name="complete_task",
            arguments={"user_id": "mcp_user_1", "task_id": task_id},
        )
    )
    assert completed.is_error is False
    assert completed.result["task"]["status"] == "completed"

    listed = client.call_tool(
        MCPCallRequest(
            server_name="task",
            tool_name="list_tasks",
            arguments={"user_id": "mcp_user_1", "status": "completed"},
        )
    )
    assert listed.result["count"] == 1

    # 4. Research MCP Server live Tavily + SSRF block over stdio
    web_res = client.call_tool(
        MCPCallRequest(
            server_name="research",
            tool_name="search_web",
            arguments={"query": "Model Context Protocol official python sdk", "max_results": 2},
        )
    )
    assert web_res.is_error is False
    assert len(web_res.result["results"]) >= 1

    ssrf_attempt = client.call_tool(
        MCPCallRequest(
            server_name="research",
            tool_name="extract_page_content",
            arguments={"url": "http://127.0.0.1:8000/health"},
        )
    )
    assert ssrf_attempt.is_error is True


def test_mcp_permissions_validation_and_connection_errors() -> None:
    """Verify argument schema checks, path-traversal blocks, approval gates, and failure handling."""
    store = ActionStore()
    client = ORBITMCPClient.create_default(
        settings=get_settings(),
        action_store=store,
        transport="in_process",
        require_approval_for_mutations=True,
    )

    # Blocked dangerous tool names
    with pytest.raises(MCPPermissionError):
        client.call_tool(
            MCPCallRequest(
                server_name="task",
                tool_name="run_shell_command",
                arguments={"cmd": "whoami"},
            )
        )

    # Path traversal blocked in arguments
    with pytest.raises(MCPToolValidationError):
        client.call_tool(
            MCPCallRequest(
                server_name="task",
                tool_name="list_tasks",
                arguments={"user_id": "../../etc/passwd"},
            )
        )

    # Invalid JSON schema argument type rejected before server execution
    with pytest.raises(MCPToolValidationError):
        client.call_tool(
            MCPCallRequest(
                server_name="knowledge",
                tool_name="search_documents",
                arguments={"user_id": "u1", "query": "test", "top_k": "not-an-int"},
            )
        )

    # Mutation requires approved=True when require_approval_for_mutations=True
    with pytest.raises(MCPPermissionError):
        client.call_tool(
            MCPCallRequest(
                server_name="task",
                tool_name="create_task",
                arguments={"user_id": "u1", "title": "Protected task"},
                approved=False,
            )
        )

    ok_mut = client.call_tool(
        MCPCallRequest(
            server_name="task",
            tool_name="create_task",
            arguments={"user_id": "u1", "title": "Approved task"},
            approved=True,
        )
    )
    assert ok_mut.is_error is False
    assert len(store.list_tasks("u1")) == 1

    # Connection error for unknown or broken server
    with pytest.raises(MCPConnectionError):
        client.discover_tools("nonexistent_server")

    client.register_server(
        MCPServerSpec(
            name="broken_stdio",
            description="Invalid command server",
            transport="stdio",
            command="nonexistent_binary_xyz_123",
            args=[],
            allowed_tools={"ping"},
        )
    )
    with pytest.raises(MCPConnectionError):
        client.discover_tools("broken_stdio")


def test_specialist_agent_executes_mcp_tools_and_api_routes() -> None:
    """Verify ActionAgent executes MCP tools via LangChain + test FastAPI /api/v1/mcp routes."""
    store = ActionStore()
    settings = get_settings()
    mcp_client = ORBITMCPClient.create_default(
        settings=settings,
        action_store=store,
        transport="in_process",
        require_approval_for_mutations=False,
    )

    agent = ActionAgent(
        action_store=store,
        settings=settings,
        mcp_client=mcp_client,
    )
    res = agent.run(
        AgentRunRequest(
            user_id="mcp_agent_user",
            instruction="Create a high priority task titled 'Finalize MCP integration tests' with due date 2026-12-12.",
            reference_date="2026-12-10",
        )
    )
    assert res.status == "completed"
    assert any(t.tool_name == "create_task" and t.status == "success" for t in res.tool_executions)
    tasks = store.list_tasks("mcp_agent_user")
    assert len(tasks) >= 1

    # Verify FastAPI MCP endpoints
    app_client = TestClient(create_app())
    srv_resp = app_client.get("/api/v1/mcp/servers")
    assert srv_resp.status_code == 200
    assert {s["name"] for s in srv_resp.json()} == {"knowledge", "research", "task", "connectors"}

    tools_resp = app_client.get("/api/v1/mcp/tools?server_name=task")
    assert tools_resp.status_code == 200
    assert {t["tool_name"] for t in tools_resp.json()} == {
        "create_task",
        "update_task",
        "list_tasks",
        "complete_task",
    }

    call_resp = app_client.post(
        "/api/v1/mcp/call",
        json={
            "server_name": "task",
            "tool_name": "create_task",
            "arguments": {"user_id": "mcp_api_user", "title": "API MCP Task"},
        },
    )
    assert call_resp.status_code == 200
    assert call_resp.json()["result"]["task"]["title"] == "API MCP Task"
