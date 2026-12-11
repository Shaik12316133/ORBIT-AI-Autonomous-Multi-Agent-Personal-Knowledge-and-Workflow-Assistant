"""FastAPI endpoint tests for Phase 3 classification and planning APIs."""

from fastapi.testclient import TestClient

from backend.main import create_app

client = TestClient(create_app())


def test_planning_endpoints_live() -> None:
    sent_resp = client.post(
        "/api/v1/planning/sentiment",
        json={"text": "Great job on the architecture document!"},
    )
    assert sent_resp.status_code == 200
    assert sent_resp.json()["sentiment"] == "positive"

    cls_resp = client.post(
        "/api/v1/planning/classify",
        json={"text": "Research RAG architecture and write a technical article."},
    )
    assert cls_resp.status_code == 200
    cls_body = cls_resp.json()
    assert cls_body["intent"] in {"content_creation", "web_research", "multi_step"}

    plan_resp = client.post(
        "/api/v1/planning/analyze",
        json={
            "text": "Research three website development services, compare pricing, and prepare an email asking for quotations.",
            "reference_date": "2026-12-10",
        },
    )
    assert plan_resp.status_code == 200
    plan_body = plan_resp.json()
    assert plan_body["plan"]["requires_approval"] is True
    assert len(plan_body["plan"]["subtasks"]) >= 2
    assert len(plan_body["plan"]["recommended_agents"]) >= 1


def test_planning_endpoint_validates_empty_text() -> None:
    resp = client.post("/api/v1/planning/analyze", json={"text": ""})
    assert resp.status_code == 422
