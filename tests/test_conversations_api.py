"""FastAPI endpoint tests for Phase 2 session management and SSE streaming."""

from fastapi.testclient import TestClient

from backend.main import create_app

client = TestClient(create_app())


def test_conversation_crud_turns_streaming_and_isolation() -> None:
    # 1. Create session for user_1
    create_resp = client.post(
        "/api/v1/conversations",
        json={"user_id": "user_1", "title": "API Phase 2 Session"},
    )
    assert create_resp.status_code == 201
    session_id = create_resp.json()["session_id"]

    # 2. Verify user_2 cannot see or inspect user_1's session
    list_u2 = client.get("/api/v1/conversations", params={"user_id": "user_2"})
    assert list_u2.status_code == 200
    assert all(item["session_id"] != session_id for item in list_u2.json())

    detail_u2 = client.get(
        f"/api/v1/conversations/{session_id}", params={"user_id": "user_2"}
    )
    assert detail_u2.status_code == 404

    # 3. Non-streaming turn
    turn_resp = client.post(
        f"/api/v1/conversations/{session_id}/messages",
        json={
            "user_id": "user_1",
            "message": "Remember that my favorite framework is LangGraph. Reply OK.",
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    assert turn_resp.status_code == 200
    turn_body = turn_resp.json()
    assert turn_body["session_usage"]["turn_count"] == 1
    assert turn_body["turn_cost_usd"] > 0

    # 4. SSE streaming turn
    with client.stream(
        "POST",
        f"/api/v1/conversations/{session_id}/stream",
        json={
            "user_id": "user_1",
            "message": "Which framework did I say is my favorite?",
            "temperature": 0.0,
            "max_tokens": 256,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")
        raw_sse = "".join(stream_resp.iter_text())

    assert "event: meta" in raw_sse
    assert "event: delta" in raw_sse
    assert "event: done" in raw_sse
    assert "LangGraph" in raw_sse

    # 5. Summarize keeping 2 most recent messages
    sum_resp = client.post(
        f"/api/v1/conversations/{session_id}/summarize",
        params={"user_id": "user_1", "keep_messages": 2},
    )
    assert sum_resp.status_code == 200
    sum_body = sum_resp.json()
    assert sum_body["summarized"] is True
    assert sum_body["archived_added"] == 2
    assert "LangGraph" in (sum_body["rolling_summary"] or "")

    # 6. Delete session
    del_resp = client.delete(
        f"/api/v1/conversations/{session_id}", params={"user_id": "user_1"}
    )
    assert del_resp.status_code == 204
