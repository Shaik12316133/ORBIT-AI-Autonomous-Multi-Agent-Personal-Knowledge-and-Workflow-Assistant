"""FastAPI endpoint tests for Phase 4 Knowledge & RAG APIs."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.dependencies import get_rag_service
from backend.core.config import get_settings
from backend.main import create_app
from backend.rag.embeddings import EmbeddingService
from backend.rag.retrieval import RAGService
from backend.rag.vectorstore import KnowledgeVectorStore

SYMPTOMS_PDF = (
    Path(__file__).resolve().parents[1] / "legacy_course_code" / "symptoms.pdf"
)


def test_knowledge_api_upload_search_query_and_delete(tmp_path: Path) -> None:
    app = create_app()
    settings = get_settings()
    emb = EmbeddingService(settings)
    isolated_store = KnowledgeVectorStore(
        persist_directory=tmp_path / "api_chroma",
        collection_name="api_knowledge_test",
        embedding_service=emb,
        settings=settings,
    )
    isolated_rag = RAGService(
        settings=settings,
        embedding_service=emb,
        vectorstore=isolated_store,
    )
    app.dependency_overrides[get_rag_service] = lambda: isolated_rag
    client = TestClient(app)

    # 1. Text ingestion
    txt_resp = client.post(
        "/api/v1/knowledge/ingest/text",
        json={
            "user_id": "api_rag_user",
            "filename": "architecture_notes.md",
            "content": "ORBIT uses FastAPI as the application gateway and ChromaDB for vector storage.",
        },
    )
    assert txt_resp.status_code == 201
    txt_doc_id = txt_resp.json()["document"]["doc_id"]

    # 2. Multipart PDF file upload
    pdf_bytes = SYMPTOMS_PDF.read_bytes()
    file_resp = client.post(
        "/api/v1/knowledge/ingest/file",
        data={"user_id": "api_rag_user", "chunk_size": "160", "chunk_overlap": "30"},
        files={"file": ("symptoms.pdf", pdf_bytes, "application/pdf")},
    )
    assert file_resp.status_code == 201
    pdf_doc_id = file_resp.json()["document"]["doc_id"]
    assert file_resp.json()["document"]["page_count"] == 25

    # 3. List documents (isolated by user)
    list_resp = client.get("/api/v1/knowledge/documents", params={"user_id": "api_rag_user"})
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 2

    # 4. Semantic search
    search_resp = client.post(
        "/api/v1/knowledge/search",
        json={
            "user_id": "api_rag_user",
            "query": "Which database does ORBIT use for vector storage?",
            "top_k": 3,
        },
    )
    assert search_resp.status_code == 200
    assert any("ChromaDB" in c["content"] for c in search_resp.json())

    # 5. Grounded RAG query
    query_resp = client.post(
        "/api/v1/knowledge/query",
        json={
            "user_id": "api_rag_user",
            "query": "According to architecture_notes.md, what does ORBIT use for vector storage?",
            "doc_ids": [txt_doc_id],
        },
    )
    assert query_resp.status_code == 200
    q_body = query_resp.json()
    assert q_body["abstained"] is False
    assert "ChromaDB" in q_body["answer"]
    assert len(q_body["citations"]) >= 1

    # 6. Delete uploaded PDF
    del_resp = client.delete(
        f"/api/v1/knowledge/documents/{pdf_doc_id}",
        params={"user_id": "api_rag_user"},
    )
    assert del_resp.status_code == 200
    assert del_resp.json()["doc_id"] == pdf_doc_id
