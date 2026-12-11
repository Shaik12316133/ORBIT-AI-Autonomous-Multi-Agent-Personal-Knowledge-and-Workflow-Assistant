"""Pydantic schemas for document ingestion, embeddings, vector retrieval, and grounded RAG."""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentRecord(BaseModel):
    """Metadata record for an ingested document stored per user."""

    doc_id: str
    user_id: str
    filename: str
    file_type: Literal["pdf", "txt", "md"]
    source: str
    page_count: int = Field(..., ge=1)
    chunk_count: int = Field(..., ge=1)
    chunk_size: int = Field(..., ge=1)
    chunk_overlap: int = Field(..., ge=0)
    content_sha256: str
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestTextRequest(BaseModel):
    """Request to ingest or update a plain-text or markdown document."""

    user_id: str = Field(..., min_length=1, max_length=128)
    filename: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)
    doc_id: str | None = Field(default=None, max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_size: int | None = Field(default=None, ge=50, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)


class IngestResult(BaseModel):
    """Outcome of ingesting or updating a document."""

    document: DocumentRecord
    replaced_existing: bool = False
    chunks_indexed: int


class RetrievedChunk(BaseModel):
    """Single retrieved chunk with similarity, lexical, and rerank scores."""

    chunk_id: str
    doc_id: str
    filename: str
    page: int
    chunk_index: int
    content: str
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    distance: float
    bm25_score: float | None = None
    rerank_score: float | None = None
    retrieval_mode: str = "dense"
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """Source citation linked to a grounded RAG answer."""

    source_index: int = Field(..., ge=1)
    doc_id: str
    filename: str
    page: int
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    excerpt: str


class RAGSearchRequest(BaseModel):
    """Semantic search request over user-owned documents."""

    user_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = None
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)


class RAGQueryRequest(BaseModel):
    """Question-answering request against the user's knowledge base."""

    user_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = None
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)


class RAGQueryResponse(BaseModel):
    """Grounded RAG response with citations, abstention indicator, and provenance."""

    query: str
    answer: str
    grounded: bool
    abstained: bool
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    model_used: str
    fallback_used: bool = False


class ChunkingEvalConfigResult(BaseModel):
    """Evaluation metrics for one (chunk_size, chunk_overlap) configuration."""

    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    queries_evaluated: int
    hit_rate_at_k: float
    mrr: float
    avg_top_similarity: float


class ChunkingEvalReport(BaseModel):
    """Comparative evaluation across multiple chunking configurations."""

    top_k: int
    best_config: ChunkingEvalConfigResult
    results: list[ChunkingEvalConfigResult]
