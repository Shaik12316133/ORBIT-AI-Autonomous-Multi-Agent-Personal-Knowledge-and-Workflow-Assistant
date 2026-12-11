"""Retrieval quality evaluation across configurable chunk sizes, overlaps, and hybrid reranking."""

import tempfile
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import chromadb
from langchain_core.documents import Document

from backend.core.config import Settings, get_settings
from backend.rag.chunking import DocumentChunker
from backend.rag.embeddings import EmbeddingService
from backend.rag.retrieval import RAGService
from backend.rag.vectorstore import KnowledgeVectorStore
from backend.schemas.rag import (
    ChunkingEvalConfigResult,
    ChunkingEvalReport,
    DocumentRecord,
    RAGSearchRequest,
)


@dataclass(frozen=True)
class RetrievalBenchmarkCase:
    """Single labeled retrieval evaluation query."""

    query: str
    expected_substring: str
    expected_page: int | None = None


class RetrievalEvaluator:
    """Empirically compares (chunk_size, chunk_overlap) settings on the full RAG pipeline."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embeddings = embedding_service or EmbeddingService(self._settings)

    def evaluate_chunking_configs(
        self,
        docs: list[Document],
        cases: list[RetrievalBenchmarkCase],
        configs: list[tuple[int, int]],
        *,
        top_k: int = 3,
    ) -> ChunkingEvalReport:
        """Index docs under each (chunk_size, chunk_overlap) and score hit_rate@k & MRR."""
        if not docs or not cases or not configs:
            raise ValueError("docs, cases, and configs must all be non-empty.")

        results: list[ChunkingEvalConfigResult] = []
        user_id = "eval_runner"
        doc_id = str(docs[0].metadata.get("doc_id", "doc_eval"))
        filename = str(docs[0].metadata.get("filename", "eval.pdf"))

        ephemeral_client = chromadb.EphemeralClient()

        with tempfile.TemporaryDirectory() as tmp_dir:
            for idx, (chunk_size, chunk_overlap) in enumerate(configs):
                collection_name = f"eval_{idx}_{uuid4().hex[:8]}"
                store = KnowledgeVectorStore(
                    persist_directory=Path(tmp_dir),
                    collection_name=collection_name,
                    embedding_service=self._embeddings,
                    settings=self._settings,
                    client=ephemeral_client,
                )
                rag = RAGService(
                    settings=self._settings,
                    embedding_service=self._embeddings,
                    vectorstore=store,
                )
                chunker = DocumentChunker(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    tokenizer_model=self._settings.orbit_embedding_model,
                )
                chunks, ids = chunker.split_documents(docs)
                record = DocumentRecord(
                    doc_id=doc_id,
                    user_id=user_id,
                    filename=filename,
                    file_type="pdf",
                    source=filename,
                    page_count=len(docs),
                    chunk_count=len(chunks),
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    content_sha256="eval",
                )
                store.upsert_document(record, chunks, ids)

                hits = 0
                rr_sum = 0.0
                top_sims: list[float] = []

                for case in cases:
                    retrieved = rag.semantic_search(
                        RAGSearchRequest(
                            user_id=user_id,
                            query=case.query,
                            top_k=top_k,
                            min_similarity=0.0,
                        )
                    )
                    if retrieved:
                        top_sims.append(
                            retrieved[0].rerank_score
                            if retrieved[0].rerank_score is not None
                            else retrieved[0].similarity_score
                        )
                    target = case.expected_substring.lower()
                    matched_rank = None
                    for rank, chunk in enumerate(retrieved, start=1):
                        text_ok = target in chunk.content.lower()
                        page_ok = (
                            case.expected_page is None
                            or chunk.page == case.expected_page
                        )
                        if text_ok and page_ok:
                            matched_rank = rank
                            break
                    if matched_rank is not None:
                        hits += 1
                        rr_sum += 1.0 / matched_rank

                ephemeral_client.delete_collection(collection_name)

                n = len(cases)
                results.append(
                    ChunkingEvalConfigResult(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        chunk_count=len(chunks),
                        queries_evaluated=n,
                        hit_rate_at_k=round(hits / n, 4),
                        mrr=round(rr_sum / n, 4),
                        avg_top_similarity=round(
                            sum(top_sims) / max(1, len(top_sims)), 4
                        ),
                    )
                )

        best = max(
            results,
            key=lambda r: (r.mrr, r.hit_rate_at_k, r.avg_top_similarity),
        )
        return ChunkingEvalReport(top_k=top_k, best_config=best, results=results)
