"""FastAPI endpoint tests for Phase 1 (/health and /api/v1/chat)."""

from fastapi.testclient import TestClient

from backend.main import create_app

client = TestClient(create_app())


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "ORBIT AI"
    assert body["active_provider"]["provider"] == "groq"
    assert body["active_provider"]["configured"] is True


def test_list_roles_and_providers_endpoints() -> None:
    roles_resp = client.get("/api/v1/chat/roles")
    assert roles_resp.status_code == 200
    role_names = {r["name"] for r in roles_resp.json()}
    assert {"orbit_assistant", "concise_advisor", "technical_architect", "research_analyst"} <= role_names

    providers_resp = client.get("/api/v1/chat/providers")
    assert providers_resp.status_code == 200
    assert {"groq", "huggingface", "ollama"} <= set(providers_resp.json())

    readiness_resp = client.get("/api/v1/chat/providers/readiness")
    assert readiness_resp.status_code == 200
    by_name = {item["provider"]: item for item in readiness_resp.json()}
    assert by_name["groq"]["configured"] is True
    assert "huggingface" in by_name
    assert "ollama" in by_name


def test_chat_endpoint_live_groq() -> None:
    resp = client.post(
        "/api/v1/chat",
        json={
            "message": "Reply with the single word: READY",
            "role": "concise_advisor",
            "temperature": 0.0,
            "max_tokens": 64,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "groq"
    assert len(body["reply"].strip()) > 0
    assert body["usage"]["total_tokens"] > 0


def test_chat_endpoint_rejects_unsupported_provider() -> None:
    resp = client.post(
        "/api/v1/chat",
        json={"message": "Hello", "provider": "nonexistent_provider"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "unsupported_provider"


def test_chat_endpoint_validates_empty_message() -> None:
    resp = client.post("/api/v1/chat", json={"message": ""})
    assert resp.status_code == 422
