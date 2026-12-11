"""Unit tests for common tool interface, retries, validation, SSRF safety, and utilities."""

import json

import pytest
from pydantic import BaseModel, Field

from backend.tools.action_tools import ActionStore, create_action_tools
from backend.tools.base import ToolExecutionTracker, build_validated_tool
from backend.tools.content_tools import analyze_content_quality
from backend.tools.research_tools import _validate_public_http_url
from backend.tools.utility_tools import evaluate_math_expression, resolve_relative_date


class _EchoArgs(BaseModel):
    text: str = Field(..., min_length=1)
    api_key: str = Field(default="secret")


def test_validated_tool_retries_tracks_and_handles_failures() -> None:
    tracker = ToolExecutionTracker()
    attempts = {"count": 0}

    def flaky(text: str, api_key: str) -> dict:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient timeout")
        return {"echo": text}

    tool = build_validated_tool(
        name="flaky_echo",
        description="Flaky test tool.",
        args_schema=_EchoArgs,
        func=flaky,
        tracker=tracker,
        max_retries=1,
        retry_delay_seconds=0.01,
    )
    out = json.loads(tool.invoke({"text": "hello", "api_key": "gsk_super_secret"}))
    assert out == {"echo": "hello"}

    records = tracker.entries()
    assert len(records) == 1
    assert records[0].status == "success"
    assert records[0].attempts == 2
    assert records[0].arguments["api_key"] == "***REDACTED***"

    def always_fails(text: str, api_key: str) -> dict:
        raise ValueError("permanent failure")

    fail_tool = build_validated_tool(
        name="broken_tool",
        description="Always fails.",
        args_schema=_EchoArgs,
        func=always_fails,
        tracker=tracker,
        max_retries=0,
        retry_delay_seconds=0.0,
    )
    err_out = json.loads(fail_tool.invoke({"text": "x"}))
    assert err_out["ok"] is False
    assert "permanent failure" in err_out["error"]


def test_ssrf_url_guard_blocks_private_and_local_hosts() -> None:
    assert _validate_public_http_url("https://example.com/docs") == "https://example.com/docs"
    for bad in (
        "http://localhost:8000/admin",
        "http://127.0.0.1:5432",
        "http://169.254.169.254/latest/meta-data",
        "ftp://example.com/file",
    ):
        with pytest.raises(ValueError):
            _validate_public_http_url(bad)


def test_utility_and_content_tools() -> None:
    math_res = evaluate_math_expression("(120 * 3) + 40 / 2")
    assert math_res["result"] == 380

    with pytest.raises(ValueError):
        evaluate_math_expression("__import__('os').system('echo hi')")

    date_res = resolve_relative_date("tomorrow", reference_date="2026-12-10")
    assert date_res["resolved_date"] == "2026-12-11"

    quality = analyze_content_quality(
        "# Title\n\nShort draft without enough words. See [Source 1].", min_words=50
    )
    assert quality["heading_count"] == 1
    assert quality["has_citations"] is True
    assert quality["meets_structure_bar"] is False


def test_action_tools_user_isolation_and_approval_queue() -> None:
    store = ActionStore()
    tracker = ToolExecutionTracker()
    alice_tools = {t.name: t for t in create_action_tools(store, user_id="alice", tracker=tracker)}
    bob_tools = {t.name: t for t in create_action_tools(store, user_id="bob", tracker=tracker)}

    created = json.loads(
        alice_tools["create_task"].invoke(
            {"title": "Book hotel", "priority": "high", "due_date": "2026-12-11"}
        )
    )
    task_id = created["task"]["task_id"]

    assert json.loads(bob_tools["list_tasks"].invoke({}))["count"] == 0
    assert json.loads(alice_tools["list_tasks"].invoke({}))["count"] == 1

    draft_res = json.loads(
        alice_tools["draft_email"].invoke(
            {
                "recipient": "hotel@example.com",
                "subject": "Revised Quotation",
                "body": "Please send an updated quote.",
                "task_id": task_id,
            }
        )
    )
    assert draft_res["requires_approval"] is True
    assert len(store.list_approvals("alice")) == 1
    assert len(store.list_approvals("bob")) == 0


def test_knowledge_tools_multi_document_listing_reading_and_filtering(tmp_path: Path) -> None:
    import chromadb
    from backend.core.config import get_settings
    from backend.rag.embeddings import EmbeddingService
    from backend.rag.retrieval import RAGService
    from backend.rag.vectorstore import KnowledgeVectorStore
    from backend.schemas.rag import IngestTextRequest
    from backend.tools.knowledge_tools import create_knowledge_tools

    settings = get_settings()
    emb = EmbeddingService(settings)
    store = KnowledgeVectorStore(
        persist_directory=tmp_path / "kt_chroma",
        collection_name="kt_multi_doc",
        embedding_service=emb,
        settings=settings,
        client=chromadb.EphemeralClient(),
    )
    rag = RAGService(settings=settings, embedding_service=emb, vectorstore=store)
    rag.ingest_text(
        IngestTextRequest(
            user_id="cv_user",
            filename="Drive Details.md",
            content="Role: AI Engineer. Required Skills: Python, PyTorch, LangGraph, RAG, Docker.",
        )
    )
    rag.ingest_text(
        IngestTextRequest(
            user_id="cv_user",
            filename="My_CV.md",
            content="Candidate Resume: Experience in Python, FastAPI, SQL, and Scikit-Learn.",
        )
    )

    tools = {t.name: t for t in create_knowledge_tools(rag, user_id="cv_user")}
    listed = json.loads(tools["list_user_documents"].invoke({}))
    assert listed["count"] == 2
    assert {d["filename"] for d in listed["documents"]} == {"Drive Details.md", "My_CV.md"}

    full_cv = json.loads(tools["read_document_content"].invoke({"filename": "CV"}))
    assert full_cv["ok"] is True
    assert full_cv["filename"] == "My_CV.md"
    assert "Scikit-Learn" in full_cv["content"]

    filtered_drive = json.loads(
        tools["search_user_documents"].invoke(
            {"query": "Required skills", "filename": "Drive Details"}
        )
    )
    assert filtered_drive["count"] >= 1
    assert all(r["filename"] == "Drive Details.md" for r in filtered_drive["results"])
