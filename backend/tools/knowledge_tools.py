"""Knowledge & RAG tools wrapping Phase 4 RAGService with strict user_id scoping."""

from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from backend.rag.retrieval import RAGService
from backend.schemas.rag import RAGQueryRequest, RAGSearchRequest
from backend.tools.base import ToolExecutionTracker, build_validated_tool


class _ListDocsArgs(BaseModel):
    pass


class _SearchDocsArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Semantic search query.")
    top_k: int = Field(default=3, ge=1, le=8, description="Number of chunks to retrieve.")
    filename: str | None = Field(
        default=None,
        max_length=255,
        description="Optional uploaded filename (or partial match) to filter search strictly to one document.",
    )


class _ReadDocArgs(BaseModel):
    filename: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Uploaded filename (or partial match, e.g. 'CV' or 'Drive Details.pdf') to read completely.",
    )
    max_chars: int = Field(
        default=2800,
        ge=500,
        le=12000,
        description="Maximum character budget to return from the document.",
    )


class _QueryKnowledgeArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Question to answer from documents.")
    top_k: int = Field(default=3, ge=1, le=8, description="Maximum source chunks to ground on.")


def _resolve_doc_ids(rag_service: RAGService, user_id: str, filename_hint: str | None) -> list[str] | None:
    if not filename_hint or not filename_hint.strip():
        return None
    target = filename_hint.strip().lower()
    docs = rag_service.list_documents(user_id)
    exact = [d.doc_id for d in docs if d.filename.lower() == target]
    if exact:
        return exact
    partial = [d.doc_id for d in docs if target in d.filename.lower()]
    return partial or None


def create_knowledge_tools(
    rag_service: RAGService,
    *,
    user_id: str,
    tracker: ToolExecutionTracker | None = None,
) -> list[StructuredTool]:
    """Build user-scoped multi-document listing, reading, search, and RAG Q&A tools."""

    def _list_docs() -> dict[str, Any]:
        docs = rag_service.list_documents(user_id)
        return {
            "ok": True,
            "count": len(docs),
            "documents": [
                {
                    "doc_id": d.doc_id,
                    "filename": d.filename,
                    "file_type": d.file_type,
                    "page_count": d.page_count,
                    "chunk_count": d.chunk_count,
                }
                for d in docs
            ],
        }

    def _read_doc(filename: str, max_chars: int = 2800) -> dict[str, Any]:
        matched_ids = _resolve_doc_ids(rag_service, user_id, filename)
        docs = rag_service.list_documents(user_id)
        if not matched_ids:
            return {
                "ok": False,
                "error": f"No uploaded document matched '{filename}'.",
                "available_filenames": [d.filename for d in docs],
            }
        doc_rec = next((d for d in docs if d.doc_id == matched_ids[0]), None)
        chunks = rag_service._vectorstore.get_user_chunks(
            user_id=user_id, doc_ids=[matched_ids[0]]
        )
        ordered = sorted(chunks, key=lambda c: (c.page, c.chunk_index))
        assembled: list[str] = []
        used = 0
        for ch in ordered:
            block = f"[Page {ch.page}] {ch.content}"
            if used + len(block) > max_chars and assembled:
                break
            assembled.append(block)
            used += len(block) + 2
        return {
            "ok": True,
            "filename": doc_rec.filename if doc_rec else filename,
            "page_count": doc_rec.page_count if doc_rec else 1,
            "content": "\n\n".join(assembled)[:max_chars],
        }

    def _search_docs(
        query: str, top_k: int = 3, filename: str | None = None
    ) -> dict[str, Any]:
        doc_ids = _resolve_doc_ids(rag_service, user_id, filename)
        chunks = rag_service.semantic_search(
            RAGSearchRequest(
                user_id=user_id,
                query=query,
                top_k=top_k,
                doc_ids=doc_ids,
            )
        )
        return {
            "ok": True,
            "count": len(chunks),
            "results": [
                {
                    "filename": c.filename,
                    "page": c.page,
                    "excerpt": c.content[:650],
                }
                for c in chunks
            ],
        }

    def _query_kb(query: str, top_k: int = 3) -> dict[str, Any]:
        resp = rag_service.answer_question(
            RAGQueryRequest(user_id=user_id, query=query, top_k=top_k)
        )
        return {
            "ok": True,
            "answer": resp.answer,
            "grounded": resp.grounded,
            "abstained": resp.abstained,
            "citations": [c.model_dump(mode="json") for c in resp.citations],
        }

    return [
        build_validated_tool(
            name="list_user_documents",
            description="List all documents (PDF, TXT, MD) currently uploaded by the user.",
            args_schema=_ListDocsArgs,
            func=_list_docs,
            tracker=tracker,
        ),
        build_validated_tool(
            name="read_document_content",
            description=(
                "Read the complete page-ordered text of a specific uploaded document by filename "
                "(best for analyzing a CV/resume or reviewing an entire document)."
            ),
            args_schema=_ReadDocArgs,
            func=_read_doc,
            tracker=tracker,
        ),
        build_validated_tool(
            name="search_user_documents",
            description=(
                "Search the user's uploaded documents using hybrid semantic + keyword retrieval. "
                "Optionally pass `filename` to search within a specific document."
            ),
            args_schema=_SearchDocsArgs,
            func=_search_docs,
            tracker=tracker,
        ),
        build_validated_tool(
            name="query_knowledge_base",
            description=(
                "Answer a targeted question strictly grounded in the user's uploaded documents with page citations."
            ),
            args_schema=_QueryKnowledgeArgs,
            func=_query_kb,
            tracker=tracker,
        ),
    ]
