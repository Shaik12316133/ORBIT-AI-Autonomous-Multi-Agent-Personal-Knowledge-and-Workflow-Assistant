"""Tests for ChatGPT-style ORBIT Connectors (PostgreSQL store, HTTP clients, approval gates, MCP & API)."""

import base64
import json
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.agents.action_agent import ActionAgent
from backend.connectors import ConnectorService, ConnectorStore
from backend.core.config import get_settings
from backend.core.exceptions import MCPPermissionError
from backend.database.postgres import PostgresDatabaseManager
from backend.main import create_app
from backend.schemas.agents import AgentResult, AgentRunRequest, ToolExecutionRecord
from backend.schemas.connectors import ConnectorConnectRequest
from backend.schemas.mcp import MCPCallRequest
from backend.services.mcp_client import ORBITMCPClient
from backend.tools.action_tools import ActionStore
from backend.tools.base import ToolExecutionTracker
from frontend.api_client import OrbitAPIClient


def _mock_connectors_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        path = request.url.path
        method = request.method

        # GitHub REST API
        if host == "api.github.com":
            if method == "GET" and path == "/user":
                return httpx.Response(200, json={"login": "orbit_dev", "name": "ORBIT Dev"})
            if method == "GET" and path == "/search/repositories":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "full_name": "orbit/ai-assistant",
                                "description": "Multi-agent assistant",
                                "stargazers_count": 42,
                                "language": "Python",
                                "html_url": "https://github.com/orbit/ai-assistant",
                            }
                        ]
                    },
                )
            if method == "GET" and path == "/repos/orbit/ai-assistant/contents/README.md":
                encoded = base64.b64encode(b"# ORBIT AI\nConnector test").decode("ascii")
                return httpx.Response(
                    200,
                    json={"path": "README.md", "html_url": "https://github.com/orbit/ai-assistant/blob/main/README.md", "content": encoded},
                )
            if method == "POST" and path == "/repos/orbit/ai-assistant/issues":
                body = json.loads(request.content.decode("utf-8"))
                return httpx.Response(
                    201,
                    json={"number": 7, "title": body["title"], "state": "open", "html_url": "https://github.com/orbit/ai-assistant/issues/7"},
                )

        # Notion REST API
        if host == "api.notion.com":
            if method == "GET" and path == "/v1/users/me":
                return httpx.Response(200, json={"id": "bot_1", "name": "ORBIT Notion"})
            if method == "POST" and path == "/v1/search":
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "id": "page_abc",
                                "url": "https://notion.so/page_abc",
                                "last_edited_time": "2026-12-11T10:00:00Z",
                                "properties": {"title": {"type": "title", "title": [{"plain_text": "Roadmap"}]}},
                            }
                        ]
                    },
                )
            if method == "POST" and path == "/v1/pages":
                return httpx.Response(200, json={"id": "page_new", "url": "https://notion.so/page_new"})

        # Google Calendar & Drive & Gmail REST APIs
        if host == "www.googleapis.com":
            if path.startswith("/calendar/v3/users/me/calendarList"):
                return httpx.Response(200, json={"items": [{"summary": "Primary Calendar"}]})
            if path.startswith("/calendar/v3/calendars/") and method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": "ev_1",
                                "summary": "Sprint Sync",
                                "start": {"dateTime": "2026-12-12T10:00:00Z"},
                                "end": {"dateTime": "2026-12-12T10:30:00Z"},
                                "htmlLink": "https://calendar.google.com/event?eid=ev_1",
                            }
                        ]
                    },
                )
            if path.startswith("/calendar/v3/calendars/") and method == "POST":
                body = json.loads(request.content.decode("utf-8"))
                return httpx.Response(
                    200,
                    json={"id": "ev_created", "summary": body["summary"], "htmlLink": "https://calendar.google.com/event?eid=ev_created"},
                )
            if path == "/drive/v3/about":
                return httpx.Response(200, json={"user": {"emailAddress": "dev@example.com"}})
            if path == "/drive/v3/files":
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {
                                "id": "drv_1",
                                "name": "Architecture Notes",
                                "mimeType": "application/vnd.google-apps.document",
                            }
                        ]
                    },
                )
            if path == "/drive/v3/files/drv_1":
                return httpx.Response(
                    200,
                    json={
                        "id": "drv_1",
                        "name": "Architecture Notes",
                        "mimeType": "application/vnd.google-apps.document",
                        "webViewLink": "https://docs.google.com/document/d/drv_1",
                    },
                )
            if path == "/drive/v3/files/drv_1/export":
                return httpx.Response(200, text="Exported Google Doc specification.")

        if host == "gmail.googleapis.com":
            if path.endswith("/profile"):
                return httpx.Response(200, json={"emailAddress": "dev@gmail.com"})
            if path.endswith("/messages") and method == "GET":
                return httpx.Response(200, json={"messages": [{"id": "msg_1"}]})
            if path.endswith("/messages/msg_1"):
                return httpx.Response(
                    200,
                    json={
                        "id": "msg_1",
                        "snippet": "Hotel quote attached",
                        "payload": {
                            "headers": [
                                {"name": "Subject", "value": "Revised Hotel Quote"},
                                {"name": "From", "value": "sales@hotel.example"},
                                {"name": "Date", "value": "2026-12-11"},
                            ]
                        },
                    },
                )
            if path.endswith("/messages/send"):
                return httpx.Response(200, json={"id": "sent_1"})

        return httpx.Response(404, json={"error": f"Unhandled mock path: {host}{path}"})

    return httpx.MockTransport(handler)


def test_connectors_catalog_masking_http_tools_and_approval_gate() -> None:
    http_client = httpx.Client(transport=_mock_connectors_transport())
    action_store = ActionStore()
    service = ConnectorService(
        store=ConnectorStore(),
        action_store=action_store,
        http_client=http_client,
    )
    uid = "conn_user_1"

    # 1. All 5 ChatGPT-style connectors are registered cleanly
    initial = service.list_connectors(uid)
    assert [c.connector_id for c in initial] == [
        "gmail",
        "google_calendar",
        "google_drive",
        "github",
        "notion",
    ]
    assert all(not c.configured for c in initial)

    # 2. Connect & verify all 5 services with secret masking
    gh_summary, gh_test = service.connect(
        user_id=uid,
        connector_id="github",
        request=ConnectorConnectRequest(
            user_id=uid,
            values={"token": "ghp_supersecret_token_9999", "default_repo": "orbit/ai-assistant"},
        ),
    )
    assert gh_test is not None and gh_test.ok is True
    assert gh_test.account_label == "@orbit_dev"
    assert "ghp_supersecret_token_9999" not in json.dumps(gh_summary.model_dump(mode="json"))
    assert gh_summary.masked_values["token"].startswith("ghp_")

    _, n_test = service.connect(
        user_id=uid,
        connector_id="notion",
        request=ConnectorConnectRequest(user_id=uid, values={"api_key": "ntn_secret_12345678"}),
    )
    assert n_test is not None and n_test.ok is True

    _, cal_test = service.connect(
        user_id=uid,
        connector_id="google_calendar",
        request=ConnectorConnectRequest(user_id=uid, values={"access_token": "ya29.cal_token_1234"}),
    )
    assert cal_test is not None and cal_test.ok is True

    _, drv_test = service.connect(
        user_id=uid,
        connector_id="google_drive",
        request=ConnectorConnectRequest(user_id=uid, values={"access_token": "ya29.drv_token_1234"}),
    )
    assert drv_test is not None and drv_test.ok is True

    _, gm_test = service.connect(
        user_id=uid,
        connector_id="gmail",
        request=ConnectorConnectRequest(user_id=uid, values={"access_token": "ya29.gmail_token_1234"}),
    )
    assert gm_test is not None and gm_test.ok is True

    # User isolation check: other_user must NOT see conn_user_1's tokens or active state
    other_conns = service.list_connectors("other_user")
    assert all(not c.configured for c in other_conns)

    # 3. Read tools work immediately; write tools queue cleanly behind human approval
    tracker = ToolExecutionTracker()
    tools = {t.name: t for t in service.build_langchain_tools(user_id=uid, tracker=tracker)}
    assert {
        "search_gmail_messages",
        "list_calendar_events",
        "search_drive_files",
        "read_drive_file",
        "search_github_repos",
        "read_github_file",
        "search_notion_pages",
        "create_github_issue",
        "send_gmail_message",
    }.issubset(tools.keys())

    gh_repos = json.loads(tools["search_github_repos"].invoke({"query": "orbit"}))
    assert gh_repos["repos"][0]["full_name"] == "orbit/ai-assistant"

    drv_doc = json.loads(tools["read_drive_file"].invoke({"file_id": "drv_1"}))
    assert "Exported Google Doc specification" in drv_doc["file"]["content"]

    gmail_hits = json.loads(tools["search_gmail_messages"].invoke({"query": "Hotel"}))
    assert gmail_hits["messages"][0]["subject"] == "Revised Hotel Quote"

    cal_events = json.loads(tools["list_calendar_events"].invoke({}))
    assert cal_events["events"][0]["summary"] == "Sprint Sync"

    notion_pages = json.loads(tools["search_notion_pages"].invoke({"query": "Roadmap"}))
    assert notion_pages["pages"][0]["title"] == "Roadmap"

    # Mutating write tool queues an approval record instead of executing unapproved
    queued = json.loads(
        tools["create_github_issue"].invoke(
            {"title": "Add automated tests", "body": "Verify connector writes"}
        )
    )
    assert queued["queued_for_approval"] is True
    assert len(action_store.list_approvals(uid)) == 1

    # ActionAgent enforces requires_approval on connector write tools
    agent = ActionAgent(action_store=action_store, connector_service=service, settings=get_settings())
    post = agent.postprocess_result(
        AgentResult(agent_name="action_agent", status="completed", summary="Queued GitHub issue"),
        tracker=tracker,
        request=AgentRunRequest(user_id=uid, instruction="Open GitHub issue"),
    )
    assert post.requires_approval is True
    assert post.status == "awaiting_approval"

    # Once user approves, execute_pending_approvals sends the real mutation
    executed = service.execute_pending_approvals(uid, note="Go ahead")
    assert len(executed) == 1
    assert executed[0]["ok"] is True
    assert executed[0]["result"]["number"] == 7


def test_connectors_persist_in_postgres_and_expose_mcp_and_rest_api() -> None:
    settings = get_settings()
    if settings.orbit_persistence_backend == "postgres" and settings.database_url is not None:
        uid = f"conn_pg_{uuid4().hex[:8]}"
        db1 = PostgresDatabaseManager(settings=settings)
        try:
            s1 = ConnectorStore(db_manager=db1)
            s1.upsert(
                user_id=uid,
                connector_id="github",
                enabled=True,
                config={"default_repo": "orbit/core"},
                credentials={"token": "ghp_persist_123456"},
            )
        finally:
            db1.close()

        db2 = PostgresDatabaseManager(settings=settings)
        try:
            s2 = ConnectorStore(db_manager=db2)
            loaded = s2.get(user_id=uid, connector_id="github")
            assert loaded is not None
            assert loaded["enabled"] is True
            assert loaded["config"]["default_repo"] == "orbit/core"
            assert loaded["credentials"]["token"] == "ghp_persist_123456"
        finally:
            try:
                with db2.get_pool().connection() as conn:
                    conn.execute("DELETE FROM orbit_connectors WHERE user_id = %s", (uid,))
            finally:
                db2.close()

    # FastAPI + OrbitAPIClient + MCP 'connectors' server discovery & permission checks
    with TestClient(create_app()) as test_client:
        api = OrbitAPIClient(base_url="http://testserver", http_client=test_client)
        test_uid = f"api_conn_{uuid4().hex[:8]}"
        try:
            conns = api.list_connectors(test_uid)
            assert len(conns) == 5

            saved = api.connect_service(
                "github",
                user_id=test_uid,
                values={"token": "ghp_api_test_9876", "default_repo": "orbit/demo"},
                enabled=True,
                verify=False,
            )
            assert saved["connector"]["configured"] is True
            assert saved["connector"]["enabled"] is True
            assert "ghp_api_test_9876" not in json.dumps(saved)

            toggled = api.toggle_connector("github", user_id=test_uid, enabled=False)
            assert toggled["enabled"] is False
        finally:
            del_res = api.disconnect_service("github", user_id=test_uid)
            assert del_res["disconnected"] is True

        # MCP server registry exposes 'connectors' & blocks unapproved write calls
        mcp_servers = api.list_mcp_servers()
        assert any(s["name"] == "connectors" for s in mcp_servers)

        mcp_client = ORBITMCPClient.create_default(
            settings=settings, require_approval_for_mutations=True
        )
        with pytest.raises(MCPPermissionError):
            mcp_client.call_tool(
                MCPCallRequest(
                    server_name="connectors",
                    tool_name="send_gmail_message",
                    arguments={"user_id": "u1", "to": "a@b.com", "subject": "Hi", "body": "Hello"},
                    approved=False,
                )
            )
