"""Thin HTTP API client connecting Streamlit UI strictly to the FastAPI backend.

This module intentionally contains ZERO imports from ``backend`` and ZERO domain logic.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx


class OrbitAPIError(RuntimeError):
    """Raised when the FastAPI backend returns an error status or cannot be reached."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class OrbitAPIClient:
    """Synchronous HTTP client for ORBIT AI's FastAPI gateway."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_seconds: float = 120.0,
        http_client: Any | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("ORBIT_API_BASE_URL")
            or "http://127.0.0.1:8000"
        ).rstrip("/")
        self._timeout = timeout_seconds
        self._injected_client = http_client

    def _client(self) -> httpx.Client:
        if self._injected_client is not None:
            return self._injected_client
        return httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(self._timeout, connect=2.0),
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        files: Any | None = None,
        data: dict[str, Any] | None = None,
    ) -> Any:
        try:
            if self._injected_client is not None:
                resp = self._injected_client.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                    files=files,
                    data=data,
                )
            else:
                with self._client() as client:
                    resp = client.request(
                        method,
                        path,
                        params=params,
                        json=json_body,
                        files=files,
                        data=data,
                    )
        except Exception as exc:
            raise OrbitAPIError(503, f"Backend unreachable at {self.base_url}: {exc}") from exc

        if resp.status_code >= 400:
            detail = resp.text
            try:
                payload = resp.json()
                if isinstance(payload, dict):
                    if "error" in payload and isinstance(payload["error"], dict):
                        detail = payload["error"].get("message", detail)
                    elif "detail" in payload:
                        detail = str(payload["detail"])
            except Exception:
                pass
            raise OrbitAPIError(resp.status_code, detail)

        if resp.status_code == 204 or not resp.content:
            return None
        return resp.json()

    # ------------------------------------------------------------------
    # Health & System Configuration
    # ------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def list_provider_readiness(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/v1/chat/providers/readiness")

    def list_roles(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/v1/chat/roles")

    def get_runtime_config(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/metrics/runtime-config")

    def update_runtime_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        return self._request("PATCH", "/api/v1/metrics/runtime-config", json_body=updates)

    # ------------------------------------------------------------------
    # Multi-Agent Workflows, Article Generation & Chat Streaming
    # ------------------------------------------------------------------
    def run_workflow(
        self,
        *,
        user_id: str,
        session_id: str,
        message: str,
        reference_date: str | None = None,
        max_steps: int = 6,
        reasoning_effort: str = "auto",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "user_id": user_id,
            "session_id": session_id,
            "message": message,
            "max_steps": max_steps,
            "reasoning_effort": reasoning_effort,
        }
        if reference_date:
            payload["reference_date"] = reference_date
        return self._request("POST", "/api/v1/workflows/run", json_body=payload)

    def resume_workflow(
        self,
        *,
        user_id: str,
        session_id: str,
        approved: bool,
        note: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/workflows/resume",
            json_body={
                "user_id": user_id,
                "session_id": session_id,
                "approved": approved,
                "note": note,
            },
        )

    def get_workflow_state(self, user_id: str, session_id: str) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/workflows/{session_id}/state",
            params={"user_id": user_id},
        )

    def list_workflow_history(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            "/api/v1/workflows/history",
            params={"user_id": user_id, "limit": limit},
        )

    def run_article_workflow(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/workflows/article", json_body=payload)

    def list_generated_articles(
        self, user_id: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            "/api/v1/workflows/articles",
            params={"user_id": user_id, "limit": limit},
        )

    def create_chat_session(
        self, *, user_id: str, title: str | None = None, system_role: str = "orbit_assistant"
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"user_id": user_id, "system_role": system_role}
        if title:
            payload["title"] = title
        return self._request("POST", "/api/v1/conversations", json_body=payload)

    def list_chat_sessions(self, user_id: str) -> list[dict[str, Any]]:
        return self._request(
            "GET", "/api/v1/conversations", params={"user_id": user_id}
        )

    def get_chat_session(self, user_id: str, session_id: str) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/conversations/{session_id}",
            params={"user_id": user_id},
        )

    def stream_chat_turn(
        self,
        *,
        session_id: str,
        user_id: str,
        message: str,
    ) -> Iterator[dict[str, Any]]:
        """Yield parsed SSE events ({'event': ..., 'data': ...}) from fast conversational chat."""
        payload = {"user_id": user_id, "message": message}
        path = f"/api/v1/conversations/{session_id}/stream"
        try:
            client_ctx = (
                self._injected_client
                if self._injected_client is not None
                else httpx.Client(base_url=self.base_url, timeout=self._timeout)
            )
            with client_ctx.stream("POST", path, json=payload) as resp:
                if resp.status_code >= 400:
                    raise OrbitAPIError(resp.status_code, resp.read().decode("utf-8", "ignore"))
                current_event = "message"
                for line in resp.iter_lines():
                    if line.startswith("event:"):
                        current_event = line[6:].strip()
                    elif line.startswith("data:"):
                        raw = line[5:].strip()
                        try:
                            data = json.loads(raw)
                        except json.JSONDecodeError:
                            data = {"raw": raw}
                        yield {"event": current_event, "data": data}
        except OrbitAPIError:
            raise
        except Exception as exc:
            raise OrbitAPIError(503, f"Streaming failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Knowledge Base & RAG
    # ------------------------------------------------------------------
    def upload_document(
        self,
        *,
        user_id: str,
        filename: str,
        file_bytes: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {"user_id": user_id}
        if chunk_size is not None:
            data["chunk_size"] = str(chunk_size)
        if chunk_overlap is not None:
            data["chunk_overlap"] = str(chunk_overlap)
        return self._request(
            "POST",
            "/api/v1/knowledge/ingest/file",
            data=data,
            files={"file": (filename, file_bytes)},
        )

    def ingest_text(
        self,
        *,
        user_id: str,
        filename: str,
        content: str,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/knowledge/ingest/text",
            json_body={"user_id": user_id, "filename": filename, "content": content},
        )

    def list_documents(self, user_id: str) -> list[dict[str, Any]]:
        return self._request(
            "GET", "/api/v1/knowledge/documents", params={"user_id": user_id}
        )

    def delete_document(self, user_id: str, doc_id: str) -> dict[str, Any]:
        return self._request(
            "DELETE",
            f"/api/v1/knowledge/documents/{doc_id}",
            params={"user_id": user_id},
        )

    def search_documents(
        self, *, user_id: str, query: str, top_k: int = 4
    ) -> list[dict[str, Any]]:
        return self._request(
            "POST",
            "/api/v1/knowledge/search",
            json_body={"user_id": user_id, "query": query, "top_k": top_k},
        )

    def query_knowledge_base(
        self, *, user_id: str, query: str, top_k: int = 4
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/knowledge/query",
            json_body={"user_id": user_id, "query": query, "top_k": top_k},
        )

    # ------------------------------------------------------------------
    # Specialist Agents, Tasks & Approvals
    # ------------------------------------------------------------------
    def list_agents(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/v1/agents")

    def run_agent(
        self,
        agent_name: str,
        *,
        user_id: str,
        instruction: str,
        reference_date: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"user_id": user_id, "instruction": instruction}
        if reference_date:
            payload["reference_date"] = reference_date
        return self._request(
            "POST", f"/api/v1/agents/{agent_name}/run", json_body=payload
        )

    def get_action_state(self, user_id: str) -> dict[str, Any]:
        return self._request(
            "GET", "/api/v1/agents/actions/state", params={"user_id": user_id}
        )

    def create_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/agents/actions/tasks", json_body=payload)

    def update_task_status(
        self, *, user_id: str, task_id: str, status: str
    ) -> dict[str, Any]:
        return self._request(
            "PATCH",
            f"/api/v1/agents/actions/tasks/{task_id}",
            json_body={"user_id": user_id, "status": status},
        )

    def resolve_approval(
        self, *, user_id: str, approval_id: str, approved: bool
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/agents/actions/approvals/{approval_id}/resolve",
            json_body={"user_id": user_id, "approved": approved},
        )

    # ------------------------------------------------------------------
    # Memory & Persistence
    # ------------------------------------------------------------------
    def list_threads(self, user_id: str) -> list[dict[str, Any]]:
        return self._request(
            "GET", "/api/v1/memory/threads", params={"user_id": user_id}
        )

    def switch_thread(self, user_id: str, session_id: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/memory/threads/{session_id}/switch",
            params={"user_id": user_id},
        )

    def get_thread_messages(self, user_id: str, session_id: str) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/memory/threads/{session_id}/messages",
            params={"user_id": user_id},
        )

    def summarize_thread(self, user_id: str, session_id: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/memory/threads/{session_id}/summarize",
            params={"user_id": user_id},
        )

    def delete_thread(self, user_id: str, session_id: str) -> None:
        self._request(
            "DELETE",
            f"/api/v1/memory/threads/{session_id}",
            params={"user_id": user_id},
        )

    def list_memories(self, user_id: str) -> list[dict[str, Any]]:
        return self._request(
            "GET", "/api/v1/memory/items", params={"user_id": user_id}
        )

    def create_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/memory/items", json_body=payload)

    def search_memories(
        self, *, user_id: str, query: str, top_k: int = 5
    ) -> list[dict[str, Any]]:
        return self._request(
            "POST",
            "/api/v1/memory/items/search",
            json_body={"user_id": user_id, "query": query, "top_k": top_k},
        )

    def delete_memory(self, user_id: str, memory_id: str) -> dict[str, Any]:
        return self._request(
            "DELETE",
            f"/api/v1/memory/items/{memory_id}",
            params={"user_id": user_id},
        )

    # ------------------------------------------------------------------
    # MCP Servers & Telemetry / Logs
    # ------------------------------------------------------------------
    def list_mcp_servers(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/v1/mcp/servers")

    def list_mcp_tools(self, server_name: str | None = None) -> list[dict[str, Any]]:
        params = {"server_name": server_name} if server_name else None
        return self._request("GET", "/api/v1/mcp/tools", params=params)

    def call_mcp_tool(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/mcp/call", json_body=payload)

    def get_metrics_summary(self, user_id: str | None = None) -> dict[str, Any]:
        params = {"user_id": user_id} if user_id else None
        return self._request("GET", "/api/v1/metrics/summary", params=params)

    def get_usage_profile(self, user_id: str | None = None) -> dict[str, Any]:
        params = {"user_id": user_id} if user_id else None
        return self._request("GET", "/api/v1/metrics/usage-profile", params=params)

    def list_execution_metrics(
        self,
        *,
        user_id: str | None = None,
        agent_name: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if user_id:
            params["user_id"] = user_id
        if agent_name:
            params["agent_name"] = agent_name
        return self._request("GET", "/api/v1/metrics/executions", params=params)

    def list_logs(
        self, *, limit: int = 100, level: str | None = None
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if level:
            params["level"] = level
        return self._request("GET", "/api/v1/metrics/logs", params=params)

    # ------------------------------------------------------------------
    # ChatGPT-style External Service Connectors
    # ------------------------------------------------------------------
    def list_connectors(self, user_id: str) -> list[dict[str, Any]]:
        return self._request("GET", "/api/v1/connectors", params={"user_id": user_id})

    def connect_service(
        self,
        connector_id: str,
        *,
        user_id: str,
        values: dict[str, str],
        enabled: bool = True,
        verify: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/connectors/{connector_id}/connect",
            json_body={
                "user_id": user_id,
                "values": values,
                "enabled": enabled,
                "verify": verify,
            },
        )

    def toggle_connector(
        self, connector_id: str, *, user_id: str, enabled: bool
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/connectors/{connector_id}/toggle",
            json_body={"user_id": user_id, "enabled": enabled},
        )

    def test_connector(self, connector_id: str, *, user_id: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/connectors/{connector_id}/test",
            params={"user_id": user_id},
        )

    def disconnect_service(self, connector_id: str, *, user_id: str) -> dict[str, Any]:
        return self._request(
            "DELETE",
            f"/api/v1/connectors/{connector_id}",
            params={"user_id": user_id},
        )
