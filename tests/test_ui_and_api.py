"""Phase 11 tests: FastAPI workspace endpoints, thin OrbitAPIClient, and Streamlit UI smoke test."""

import ast
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.dependencies import get_action_store
from backend.core.logging import get_logger
from backend.main import create_app
from backend.schemas.agents import ApprovalRecord
from frontend.api_client import OrbitAPIClient, OrbitAPIError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_frontend_has_zero_backend_imports() -> None:
    """Enforce strict separation: Streamlit UI and client must never import backend modules."""
    for rel in ("frontend/api_client.py", "frontend/streamlit_app.py"):
        source = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("backend"), (
                        f"{rel} illegally imports '{alias.name}'"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("backend"), (
                    f"{rel} illegally imports from '{node.module}'"
                )


def test_orbit_api_client_tasks_approvals_logs_and_runtime_config() -> None:
    """Exercise all Phase 11 REST additions through OrbitAPIClient backed by FastAPI TestClient."""
    app = create_app()
    with TestClient(app) as test_client:
        api = OrbitAPIClient(base_url="http://testserver", http_client=test_client)

        health = api.health()
        assert health["app_name"] == "ORBIT AI"
        assert health["status"] in {"ok", "degraded"}

        # Runtime config must expose settings safely without secrets and apply updates
        cfg_before = api.get_runtime_config()
        serialized_keys = " ".join(cfg_before.keys()).lower()
        assert "api_key" not in serialized_keys
        assert "database_url" not in serialized_keys
        orig_top_k = cfg_before["orbit_rag_top_k"]

        updated = api.update_runtime_config({"orbit_rag_top_k": 5})
        assert updated["orbit_rag_top_k"] == 5
        # Restore original setting
        api.update_runtime_config({"orbit_rag_top_k": orig_top_k})

        # Task CRUD & approval queue endpoints + user isolation
        created_task = api.create_task(
            {
                "user_id": "ui_user_1",
                "title": "Review Phase 11 UI endpoints",
                "priority": "high",
                "due_date": "2026-12-12",
            }
        )
        tid = created_task["task_id"]
        assert created_task["status"] == "pending"

        upd_task = api.update_task_status(
            user_id="ui_user_1", task_id=tid, status="completed"
        )
        assert upd_task["status"] == "completed"

        with pytest.raises(OrbitAPIError) as exc_info:
            api.update_task_status(
                user_id="wrong_user", task_id=tid, status="cancelled"
            )
        assert exc_info.value.status_code == 404

        action_store = get_action_store()
        appr = action_store.add_approval(
            ApprovalRecord(
                user_id="ui_user_1",
                action_type="send_email",
                summary="Send vendor quotation email",
                payload={},
            )
        )
        resolved = api.resolve_approval(
            user_id="ui_user_1", approval_id=appr.approval_id, approved=True
        )
        assert resolved["status"] == "approved"

        # History endpoints
        assert isinstance(api.list_workflow_history("ui_user_1"), list)
        assert isinstance(api.list_generated_articles("ui_user_1"), list)

        # Redacted logs endpoint
        get_logger("phase11_ui_test").info(
            "Phase 11 UI audit db=postgresql://u:supersecretpass@localhost:5432/db"
        )
        logs = api.list_logs(limit=20, level="INFO")
        assert len(logs) >= 1
        assert any("***REDACTED***" in item["message"] for item in logs)
        assert all("supersecretpass" not in item["message"] for item in logs)

        # User profile usage & daily model limits endpoint
        usage_prof = api.get_usage_profile("ui_user_1")
        assert usage_prof["user_id"] == "ui_user_1"
        assert "provider" in usage_prof
        assert "requests_today" in usage_prof
        assert "tokens_today" in usage_prof
        assert len(usage_prof["models"]) >= 1
        assert "daily_token_limit" in usage_prof["models"][0]
        assert "tpm_limit" in usage_prof["models"][0]


def test_streamlit_app_renders_cleanly_with_apptest() -> None:
    """Smoke-test unified ChatGPT-style Streamlit UI with zero backend status clutter."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "frontend" / "streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    rendered_markdown = "\n".join(m.value for m in at.markdown)
    assert "ORBIT" in rendered_markdown
    assert "Backend OK" not in rendered_markdown
    assert "Backend Offline" not in rendered_markdown
    assert len(at.radio) == 0  # Zero manual workspace selection radios
    assert len(at.slider) == 0  # Zero manual chunk/top-k/threshold sliders
    assert len(at.selectbox) == 1  # ChatGPT-style Thinking Effort selector
    assert at.selectbox[0].value == "auto"
    assert len(at.selectbox[0].options) == 4
    assert "Auto" in at.selectbox[0].options[0]

    # Submitting a message must not create duplicate widget keys
    at.chat_input[0].set_value("Hello ORBIT").run()
    assert not at.exception
    assert len(at.selectbox) == 1


def test_root_app_entrypoint_boots_embedded_backend_and_ui() -> None:
    """Verify root app.py starts FastAPI in background and launches Streamlit UI cleanly."""
    import httpx
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception
    api_url = at.session_state["api_base_url"]
    assert api_url.startswith("http://127.0.0.1:")
    health = httpx.get(f"{api_url}/health", timeout=5.0)
    assert health.status_code == 200
    assert health.json()["app_name"] == "ORBIT AI"
    rendered_markdown = "\n".join(m.value for m in at.markdown)
    assert "ORBIT" in rendered_markdown
