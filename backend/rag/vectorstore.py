"""Vector storage supporting Neon/PostgreSQL (pgvector) and local ChromaDB."""

import json
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from backend.core.config import Settings, get_settings
from backend.core.exceptions import DocumentNotFoundError
from backend.core.logging import get_logger
from backend.rag.embeddings import EmbeddingService
from backend.schemas.rag import DocumentRecord, RetrievedChunk

if TYPE_CHECKING:
    from backend.database.postgres import PostgresDatabaseManager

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


def _format_vector_literal(vec: list[float]) -> str:
    """Format a Python float vector into pgvector literal syntax '[x1,x2,...]'."""
    return "[" + ",".join(f"{float(v):.8f}" for v in vec) + "]"


class KnowledgeVectorStore:
    """Unified RAG store backed by Neon pgvector (cloud-persistent) or ChromaDB (local)."""

    def __init__(
        self,
        *,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        embedding_service: EmbeddingService | None = None,
        settings: Settings | None = None,
        client: chromadb.ClientAPI | None = None,
        db_manager: "PostgresDatabaseManager | None" = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embeddings = embedding_service or EmbeddingService(self._settings)
        self._lock = RLock()
        self._db: "PostgresDatabaseManager | None" = None
        self._backend: str = "chroma"

        wants_pgvector = (
            self._settings.orbit_rag_backend == "pgvector"
            or (
                self._settings.orbit_rag_backend == "auto"
                and persist_directory is None
                and client is None
                and (
                    db_manager is not None
                    or (
                        self._settings.orbit_persistence_backend == "postgres"
                        and self._settings.database_url is not None
                        and bool(self._settings.database_url.get_secret_value().strip())
                    )
                )
            )
        )

        if wants_pgvector:
            from backend.database.postgres import PostgresDatabaseManager

            candidate_db = db_manager or PostgresDatabaseManager(settings=self._settings)
            try:
                candidate_db.ensure_pgvector_schema()
                self._db = candidate_db
                self._backend = "pgvector"
                logger.info("Initialized KnowledgeVectorStore with Neon/PostgreSQL pgvector.")
            except Exception as exc:
                if self._settings.orbit_rag_backend == "pgvector":
                    raise
                logger.warning(
                    "pgvector unavailable (%s); falling back to local ChromaDB.", exc
                )

        if self._backend == "chroma":
            self._persist_dir = Path(
                persist_directory or self._settings.orbit_chroma_dir
            )
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._collection_name = (
                collection_name or self._settings.orbit_chroma_collection
            )
            self._index_path = (
                self._persist_dir / f"{self._collection_name}_documents.json"
            )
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

    @property
    def backend_name(self) -> str:
        """Return active storage backend ('pgvector' or 'chroma')."""
        return self._backend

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
        """Reload document registry metadata from disk (no-op for pgvector)."""
        if self._backend == "pgvector":
            return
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
        """Index or replace all chunks belonging to (user_id, doc_id)."""
        if self._backend == "pgvector":
            return self._pgvector_upsert(record, chunks, ids)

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
                "Indexed doc_id=%s user_id=%s chunks=%d replaced=%s backend=chroma",
                record.doc_id,
                record.user_id,
                len(sanitized_chunks),
                existed,
            )
            return existed

    def _pgvector_upsert(
        self,
        record: DocumentRecord,
        chunks: list[Document],
        ids: list[str],
    ) -> bool:
        assert self._db is not None
        texts = [c.page_content for c in chunks]
        vectors = self._embeddings.embed_texts(texts) if texts else []

        with self._db.get_pool().connection() as conn:
            existing = conn.execute(
                "SELECT 1 FROM orbit_documents WHERE user_id = %s AND doc_id = %s",
                (record.user_id, record.doc_id),
            ).fetchone()
            existed = existing is not None

            if existed:
                conn.execute(
                    "DELETE FROM orbit_document_chunks WHERE user_id = %s AND doc_id = %s",
                    (record.user_id, record.doc_id),
                )

            for cid, doc, vec in zip(ids, chunks, vectors, strict=True):
                meta = _sanitize_chroma_metadata(doc.metadata)
                conn.execute(
                    """
                    INSERT INTO orbit_document_chunks (
                        chunk_id, user_id, doc_id, filename, page, chunk_index,
                        content, metadata_json, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        content = EXCLUDED.content,
                        metadata_json = EXCLUDED.metadata_json,
                        embedding = EXCLUDED.embedding
                    """,
                    (
                        str(meta.get("chunk_id", cid)),
                        record.user_id,
                        record.doc_id,
                        str(meta.get("filename", record.filename)),
                        int(meta.get("page", 1)),
                        int(meta.get("chunk_index", 0)),
                        doc.page_content,
                        json.dumps(meta),
                        _format_vector_literal(vec),
                    ),
                )

            doc_payload = {
                "_orbit_doc_fields": {
                    "source": record.source,
                    "chunk_size": record.chunk_size,
                    "chunk_overlap": record.chunk_overlap,
                },
                "user_metadata": record.metadata,
            }
            conn.execute(
                """
                INSERT INTO orbit_documents (
                    user_id, doc_id, filename, file_type, page_count, chunk_count,
                    content_sha256, metadata_json, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (user_id, doc_id) DO UPDATE SET
                    filename = EXCLUDED.filename,
                    file_type = EXCLUDED.file_type,
                    page_count = EXCLUDED.page_count,
                    chunk_count = EXCLUDED.chunk_count,
                    content_sha256 = EXCLUDED.content_sha256,
                    metadata_json = EXCLUDED.metadata_json,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    record.user_id,
                    record.doc_id,
                    record.filename,
                    record.file_type,
                    record.page_count,
                    record.chunk_count,
                    record.content_sha256,
                    json.dumps(doc_payload),
                    record.ingested_at,
                    record.updated_at,
                ),
            )

        logger.info(
            "Indexed doc_id=%s user_id=%s chunks=%d replaced=%s backend=pgvector",
            record.doc_id,
            record.user_id,
            len(chunks),
            existed,
        )
        return existed

    @staticmethod
    def _row_to_document_record(row: tuple[Any, ...]) -> DocumentRecord:
        raw_meta = dict(row[7] or {})
        extra = raw_meta.get("_orbit_doc_fields") or {}
        user_meta = (
            raw_meta.get("user_metadata")
            if "user_metadata" in raw_meta
            else raw_meta
        )
        return DocumentRecord(
            doc_id=str(row[0]),
            user_id=str(row[1]),
            filename=str(row[2]),
            file_type=row[3],
            source=str(extra.get("source") or row[2]),
            page_count=int(row[4]),
            chunk_count=int(row[5]),
            chunk_size=int(extra.get("chunk_size") or 220),
            chunk_overlap=int(extra.get("chunk_overlap") or 32),
            content_sha256=str(row[6]),
            ingested_at=row[8],
            updated_at=row[9],
            metadata=dict(user_meta or {}),
        )

    def delete_document(self, user_id: str, doc_id: str) -> DocumentRecord:
        """Delete a user-owned document and all of its vectors."""
        if self._backend == "pgvector":
            assert self._db is not None
            with self._db.get_pool().connection() as conn:
                row = conn.execute(
                    """
                    SELECT doc_id, user_id, filename, file_type, page_count, chunk_count,
                           content_sha256, metadata_json, created_at, updated_at
                    FROM orbit_documents
                    WHERE user_id = %s AND doc_id = %s
                    """,
                    (user_id, doc_id),
                ).fetchone()
                if row is None:
                    raise DocumentNotFoundError(doc_id)
                record = self._row_to_document_record(row)
                conn.execute(
                    "DELETE FROM orbit_document_chunks WHERE user_id = %s AND doc_id = %s",
                    (user_id, doc_id),
                )
                conn.execute(
                    "DELETE FROM orbit_documents WHERE user_id = %s AND doc_id = %s",
                    (user_id, doc_id),
                )
            logger.info("Deleted doc_id=%s user_id=%s backend=pgvector", doc_id, user_id)
            return record

        key = self._record_key(user_id, doc_id)
        with self._lock:
            record = self._records.get(key)
            if record is None:
                raise DocumentNotFoundError(doc_id)
            self._delete_vectors_for_doc(user_id, doc_id)
            del self._records[key]
            self._save_index()
            logger.info("Deleted doc_id=%s user_id=%s backend=chroma", doc_id, user_id)
            return record

    def list_documents(self, user_id: str) -> list[DocumentRecord]:
        """List all indexed documents belonging strictly to user_id."""
        if self._backend == "pgvector":
            assert self._db is not None
            with self._db.get_pool().connection() as conn:
                rows = conn.execute(
                    """
                    SELECT doc_id, user_id, filename, file_type, page_count, chunk_count,
                           content_sha256, metadata_json, created_at, updated_at
                    FROM orbit_documents
                    WHERE user_id = %s
                    ORDER BY updated_at DESC
                    """,
                    (user_id,),
                ).fetchall()
            return [self._row_to_document_record(r) for r in rows]

        with self._lock:
            items = [
                rec for rec in self._records.values() if rec.user_id == user_id
            ]
        return sorted(items, key=lambda r: r.updated_at, reverse=True)

    def get_document(self, user_id: str, doc_id: str) -> DocumentRecord:
        """Fetch a single document record owned by user_id."""
        if self._backend == "pgvector":
            assert self._db is not None
            with self._db.get_pool().connection() as conn:
                row = conn.execute(
                    """
                    SELECT doc_id, user_id, filename, file_type, page_count, chunk_count,
                           content_sha256, metadata_json, created_at, updated_at
                    FROM orbit_documents
                    WHERE user_id = %s AND doc_id = %s
                    """,
                    (user_id, doc_id),
                ).fetchone()
            if row is None:
                raise DocumentNotFoundError(doc_id)
            return self._row_to_document_record(row)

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
        """Vector similarity search scoped strictly by user_id and optional doc_ids."""
        if self._backend == "pgvector":
            assert self._db is not None
            q_literal = _format_vector_literal(self._embeddings.embed_query(query))
            with self._db.get_pool().connection() as conn:
                if doc_ids:
                    rows = conn.execute(
                        """
                        SELECT chunk_id, doc_id, filename, page, chunk_index, content,
                               metadata_json, (embedding <=> %s::vector) AS distance
                        FROM orbit_document_chunks
                        WHERE user_id = %s AND doc_id = ANY(%s)
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                        (q_literal, user_id, list(doc_ids), q_literal, int(top_k)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT chunk_id, doc_id, filename, page, chunk_index, content,
                               metadata_json, (embedding <=> %s::vector) AS distance
                        FROM orbit_document_chunks
                        WHERE user_id = %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                        (q_literal, user_id, q_literal, int(top_k)),
                    ).fetchall()

            out: list[RetrievedChunk] = []
            for row in rows:
                dist = float(row[7])
                sim = round(max(0.0, min(1.0, 1.0 - dist)), 4)
                out.append(
                    RetrievedChunk(
                        chunk_id=str(row[0]),
                        doc_id=str(row[1]),
                        filename=str(row[2]),
                        page=int(row[3]),
                        chunk_index=int(row[4]),
                        content=str(row[5]),
                        similarity_score=sim,
                        distance=round(dist, 4),
                        metadata=dict(row[6] or {}),
                    )
                )
            return out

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
        if self._backend == "pgvector":
            assert self._db is not None
            with self._db.get_pool().connection() as conn:
                if doc_ids:
                    rows = conn.execute(
                        """
                        SELECT chunk_id, doc_id, filename, page, chunk_index, content, metadata_json
                        FROM orbit_document_chunks
                        WHERE user_id = %s AND doc_id = ANY(%s)
                        ORDER BY doc_id, page, chunk_index
                        """,
                        (user_id, list(doc_ids)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT chunk_id, doc_id, filename, page, chunk_index, content, metadata_json
                        FROM orbit_document_chunks
                        WHERE user_id = %s
                        ORDER BY doc_id, page, chunk_index
                        """,
                        (user_id,),
                    ).fetchall()
            return [
                RetrievedChunk(
                    chunk_id=str(row[0]),
                    doc_id=str(row[1]),
                    filename=str(row[2]),
                    page=int(row[3]),
                    chunk_index=int(row[4]),
                    content=str(row[5]),
                    similarity_score=0.0,
                    distance=1.0,
                    retrieval_mode="bm25",
                    metadata=dict(row[6] or {}),
                )
                for row in rows
            ]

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
