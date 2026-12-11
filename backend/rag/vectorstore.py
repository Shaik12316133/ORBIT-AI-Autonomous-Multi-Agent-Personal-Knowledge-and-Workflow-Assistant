"""ChromaDB vector storage with user-isolated metadata filtering, upsert, and deletion."""

import json
from pathlib import Path
from threading import RLock
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from backend.core.config import Settings, get_settings
from backend.core.exceptions import DocumentNotFoundError
from backend.core.logging import get_logger
from backend.rag.embeddings import EmbeddingService
from backend.schemas.rag import DocumentRecord, RetrievedChunk

logger = get_logger("rag_vectorstore")


def _sanitize_chroma_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Ensure all metadata values conform to Chroma's scalar type requirement."""
    cleaned: dict[str, str | int | float | bool] = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            cleaned[k] = v
        elif v is not None:
            cleaned[k] = str(v)
    return cleaned


class KnowledgeVectorStore:
    """Persistent ChromaDB store paired with a user-partitioned document registry."""

    def __init__(
        self,
        *,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        embedding_service: EmbeddingService | None = None,
        settings: Settings | None = None,
        client: chromadb.ClientAPI | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._persist_dir = Path(
            persist_directory or self._settings.orbit_chroma_dir
        )
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._collection_name = (
            collection_name or self._settings.orbit_chroma_collection
        )
        self._embeddings = embedding_service or EmbeddingService(self._settings)
        self._lock = RLock()
        self._index_path = self._persist_dir / f"{self._collection_name}_documents.json"
        self._records: dict[str, DocumentRecord] = self._load_index()

        chroma_kwargs: dict[str, Any] = {
            "collection_name": self._collection_name,
            "embedding_function": self._embeddings.get_langchain_embeddings(),
            "collection_metadata": {"hnsw:space": "cosine"},
        }
        if client is not None:
            chroma_kwargs["client"] = client
        else:
            chroma_kwargs["persist_directory"] = str(self._persist_dir)

        self._vectorstore = Chroma(**chroma_kwargs)

    @staticmethod
    def _record_key(user_id: str, doc_id: str) -> str:
        return f"{user_id}::{doc_id}"

    def _load_index(self) -> dict[str, DocumentRecord]:
        if not self._index_path.exists():
            return {}
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
            return {k: DocumentRecord(**v) for k, v in raw.items()}
        except Exception as exc:
            logger.warning("Failed to load document index %s: %s", self._index_path, exc)
            return {}

    def refresh_index(self) -> None:
        """Reload document registry metadata from disk for cross-process consistency."""
        with self._lock:
            self._records = self._load_index()

    def _save_index(self) -> None:
        serialized = {
            k: rec.model_dump(mode="json") for k, rec in self._records.items()
        }
        self._index_path.write_text(
            json.dumps(serialized, indent=2), encoding="utf-8"
        )

    def upsert_document(
        self,
        record: DocumentRecord,
        chunks: list[Document],
        ids: list[str],
    ) -> bool:
        """Index or replace all chunks belonging to (user_id, doc_id).

        Returns True if an existing document was replaced.
        """
        key = self._record_key(record.user_id, record.doc_id)
        sanitized_chunks = [
            Document(
                page_content=c.page_content,
                metadata=_sanitize_chroma_metadata(c.metadata),
            )
            for c in chunks
        ]

        with self._lock:
            existed = key in self._records
            if existed:
                self._delete_vectors_for_doc(record.user_id, record.doc_id)

            self._vectorstore.add_documents(sanitized_chunks, ids=ids)
            self._records[key] = record
            self._save_index()
            logger.info(
                "Indexed doc_id=%s user_id=%s chunks=%d replaced=%s",
                record.doc_id,
                record.user_id,
                len(sanitized_chunks),
                existed,
            )
            return existed

    def delete_document(self, user_id: str, doc_id: str) -> DocumentRecord:
        """Delete a user-owned document and all of its vectors from Chroma."""
        key = self._record_key(user_id, doc_id)
        with self._lock:
            record = self._records.get(key)
            if record is None:
                raise DocumentNotFoundError(doc_id)
            self._delete_vectors_for_doc(user_id, doc_id)
            del self._records[key]
            self._save_index()
            logger.info("Deleted doc_id=%s user_id=%s", doc_id, user_id)
            return record

    def list_documents(self, user_id: str) -> list[DocumentRecord]:
        """List all indexed documents belonging strictly to user_id."""
        with self._lock:
            items = [
                rec for rec in self._records.values() if rec.user_id == user_id
            ]
        return sorted(items, key=lambda r: r.updated_at, reverse=True)

    def get_document(self, user_id: str, doc_id: str) -> DocumentRecord:
        """Fetch a single document record owned by user_id."""
        key = self._record_key(user_id, doc_id)
        with self._lock:
            record = self._records.get(key)
        if record is None:
            raise DocumentNotFoundError(doc_id)
        return record

    def similarity_search(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int = 4,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Search ChromaDB scoped strictly by user_id and optional doc_ids."""
        if doc_ids:
            if len(doc_ids) == 1:
                where_filter: dict[str, Any] = {
                    "$and": [{"user_id": user_id}, {"doc_id": doc_ids[0]}]
                }
            else:
                where_filter = {
                    "$and": [{"user_id": user_id}, {"doc_id": {"$in": doc_ids}}]
                }
        else:
            where_filter = {"user_id": user_id}

        with self._lock:
            user_doc_count = sum(
                1 for r in self._records.values() if r.user_id == user_id
            )
            if user_doc_count == 0:
                return []

            results = self._vectorstore.similarity_search_with_score(
                query,
                k=top_k,
                filter=where_filter,
            )

        retrieved: list[RetrievedChunk] = []
        for doc, distance in results:
            # With cosine space & normalized embeddings, cosine distance d in [0, 2]; similarity = 1 - d
            similarity = round(max(0.0, min(1.0, 1.0 - float(distance))), 4)
            meta = dict(doc.metadata)
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", "")),
                    doc_id=str(meta.get("doc_id", "")),
                    filename=str(meta.get("filename", "unknown")),
                    page=int(meta.get("page", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    content=doc.page_content,
                    similarity_score=similarity,
                    distance=round(float(distance), 4),
                    metadata=meta,
                )
            )

        return retrieved

    def get_user_chunks(
        self,
        *,
        user_id: str,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Fetch all stored chunks belonging strictly to user_id for lexical BM25 scoring."""
        if doc_ids:
            if len(doc_ids) == 1:
                where_filter: dict[str, Any] = {
                    "$and": [{"user_id": user_id}, {"doc_id": doc_ids[0]}]
                }
            else:
                where_filter = {
                    "$and": [{"user_id": user_id}, {"doc_id": {"$in": doc_ids}}]
                }
        else:
            where_filter = {"user_id": user_id}

        with self._lock:
            user_doc_count = sum(
                1 for r in self._records.values() if r.user_id == user_id
            )
            if user_doc_count == 0:
                return []
            raw = self._vectorstore.get(where=where_filter, include=["documents", "metadatas"])

        docs_list = raw.get("documents") or []
        metas_list = raw.get("metadatas") or []
        ids_list = raw.get("ids") or []

        chunks: list[RetrievedChunk] = []
        for cid, content, meta in zip(ids_list, docs_list, metas_list, strict=True):
            meta_dict = dict(meta or {})
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(meta_dict.get("chunk_id", cid)),
                    doc_id=str(meta_dict.get("doc_id", "")),
                    filename=str(meta_dict.get("filename", "unknown")),
                    page=int(meta_dict.get("page", 1)),
                    chunk_index=int(meta_dict.get("chunk_index", 0)),
                    content=str(content),
                    similarity_score=0.0,
                    distance=1.0,
                    retrieval_mode="bm25",
                    metadata=meta_dict,
                )
            )
        return chunks

    def _delete_vectors_for_doc(self, user_id: str, doc_id: str) -> None:
        self._vectorstore.delete(
            where={"$and": [{"user_id": user_id}, {"doc_id": doc_id}]}
        )
