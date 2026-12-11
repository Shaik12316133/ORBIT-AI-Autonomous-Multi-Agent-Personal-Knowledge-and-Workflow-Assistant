"""Knowledge base ingestion, semantic search, and grounded RAG endpoints."""

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from backend.api.dependencies import get_rag_service
from backend.rag.retrieval import RAGService
from backend.schemas.rag import (
    DocumentRecord,
    IngestResult,
    IngestTextRequest,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGSearchRequest,
    RetrievedChunk,
)

router = APIRouter(prefix="/api/v1/knowledge", tags=["Knowledge & RAG"])


@router.post("/ingest/text", response_model=IngestResult, status_code=201)
def ingest_text_document(
    request: IngestTextRequest,
    rag: RAGService = Depends(get_rag_service),
) -> IngestResult:
    """Ingest or update a plain-text or markdown document in the user's knowledge base."""
    return rag.ingest_text(request)


@router.post("/ingest/file", response_model=IngestResult, status_code=201)
async def ingest_uploaded_file(
    user_id: str = Form(..., min_length=1, max_length=128),
    file: UploadFile = File(...),
    doc_id: str | None = Form(default=None),
    chunk_size: int | None = Form(default=None, ge=50, le=4000),
    chunk_overlap: int | None = Form(default=None, ge=0, le=1000),
    rag: RAGService = Depends(get_rag_service),
) -> IngestResult:
    """Upload and index a PDF, TXT, or Markdown file into ChromaDB."""
    raw_bytes = await file.read()
    filename = file.filename or "uploaded.txt"
    return rag.ingest_bytes(
        filename=filename,
        data=raw_bytes,
        user_id=user_id,
        doc_id=doc_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


@router.get("/documents", response_model=list[DocumentRecord])
def list_user_documents(
    user_id: str = Query(..., min_length=1, max_length=128),
    rag: RAGService = Depends(get_rag_service),
) -> list[DocumentRecord]:
    """List all indexed documents belonging to user_id."""
    return rag.list_documents(user_id)


@router.delete("/documents/{doc_id}", response_model=DocumentRecord)
def delete_user_document(
    doc_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    rag: RAGService = Depends(get_rag_service),
) -> DocumentRecord:
    """Delete a user-owned document and all of its vector chunks."""
    return rag.delete_document(user_id, doc_id)


@router.post("/search", response_model=list[RetrievedChunk])
def semantic_search_documents(
    request: RAGSearchRequest,
    rag: RAGService = Depends(get_rag_service),
) -> list[RetrievedChunk]:
    """Run metadata-filtered semantic search over the user's uploaded documents."""
    return rag.semantic_search(request)


@router.post("/query", response_model=RAGQueryResponse)
def query_knowledge_base(
    request: RAGQueryRequest,
    rag: RAGService = Depends(get_rag_service),
) -> RAGQueryResponse:
    """Retrieve grounded evidence and generate a cited answer."""
    return rag.answer_question(request)
