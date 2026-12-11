"""Embeddings, ingestion, fast HF chunking, hybrid retrieval, reranking, and grounded RAG."""

from backend.rag.chunking import DocumentChunker, get_fast_chunking_tokenizer
from backend.rag.embeddings import EmbeddingService
from backend.rag.evaluator import RetrievalEvaluator
from backend.rag.hybrid import apply_mmr, bm25_search, rrf_fuse
from backend.rag.ingestion import DocumentIngestor, generate_doc_id, preprocess_text
from backend.rag.reranker import CrossEncoderReranker
from backend.rag.retrieval import RAGService
from backend.rag.vectorstore import KnowledgeVectorStore

__all__ = [
    "DocumentIngestor",
    "DocumentChunker",
    "get_fast_chunking_tokenizer",
    "EmbeddingService",
    "KnowledgeVectorStore",
    "CrossEncoderReranker",
    "bm25_search",
    "rrf_fuse",
    "apply_mmr",
    "RAGService",
    "RetrievalEvaluator",
    "generate_doc_id",
    "preprocess_text",
]
