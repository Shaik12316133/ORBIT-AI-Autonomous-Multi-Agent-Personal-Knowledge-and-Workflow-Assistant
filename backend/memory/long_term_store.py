"""Separate user-isolated Long-Term Memory manager with semantic retrieval & selective retention."""

import json
from datetime import UTC, datetime
from threading import RLock
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field

from backend.core.config import Settings, get_settings
from backend.core.exceptions import MemoryNotFoundError
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.logging import get_logger
from backend.database.postgres import PostgresDatabaseManager
from backend.rag.embeddings import EmbeddingService
from backend.rag.hybrid import tokenize_lexical
from backend.schemas.memory import (
    CreateMemoryRequest,
    LongTermMemoryRecord,
    MemoryCategory,
    MemorySearchHit,
    MemorySearchRequest,
    UpdateMemoryRequest,
)

logger = get_logger("long_term_memory")


class _ExtractedMemoryCandidate(BaseModel):
    category: MemoryCategory = "fact"
    content: str = Field(..., min_length=3, max_length=500)
    importance: float = Field(default=0.7, ge=0.0, le=1.0)


class _SelectiveRetentionOutput(BaseModel):
    should_retain: bool = False
    items: list[_ExtractedMemoryCandidate] = Field(default_factory=list)


class LongTermMemoryManager:
    """Manages durable user-scoped memories completely separate from short-term turn state."""

    def __init__(
        self,
        *,
        db_manager: PostgresDatabaseManager | None = None,
        store: BaseStore | None = None,
        llm_factory: LLMFactory | None = None,
        embedding_service: EmbeddingService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._db = db_manager
        self._store: BaseStore = store or InMemoryStore()
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._embeddings = embedding_service or EmbeddingService(self._settings)
        self._lock = RLock()
        if self._db is not None:
            self._db.ensure_schema()

    def create_or_upsert(self, request: CreateMemoryRequest) -> LongTermMemoryRecord:
        """Store a durable memory item, deduplicating identical normalized content per user."""
        cleaned = request.content.strip()
        now = datetime.now(UTC)
        existing_items = self.list_memories(request.user_id, category=request.category)
        for item in existing_items:
            if item.content.strip().lower() == cleaned.lower():
                updated = item.model_copy(
                    update={
                        "importance": max(item.importance, request.importance),
                        "source_thread_id": request.source_thread_id or item.source_thread_id,
                        "updated_at": now,
                    }
                )
                return self._save_record(updated)

        record = LongTermMemoryRecord(
            user_id=request.user_id,
            category=request.category,
            content=cleaned,
            importance=request.importance,
            source_thread_id=request.source_thread_id,
            metadata=dict(request.metadata),
            created_at=now,
            updated_at=now,
        )
        return self._save_record(record)

    def _save_record(self, record: LongTermMemoryRecord) -> LongTermMemoryRecord:
        if self._db is not None:
            pool = self._db.get_pool()
            with pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO orbit_long_term_memories
                    (memory_id, user_id, category, content, importance, source_thread_id, metadata, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                    ON CONFLICT (memory_id) DO UPDATE SET
                        category = EXCLUDED.category,
                        content = EXCLUDED.content,
                        importance = EXCLUDED.importance,
                        source_thread_id = EXCLUDED.source_thread_id,
                        metadata = EXCLUDED.metadata,
                        updated_at = EXCLUDED.updated_at
                    """,
                    (
                        record.memory_id,
                        record.user_id,
                        record.category,
                        record.content,
                        record.importance,
                        record.source_thread_id,
                        json.dumps(record.metadata),
                        record.created_at,
                        record.updated_at,
                    ),
                )

        # Also sync into LangGraph BaseStore under strict user_id namespace
        with self._lock:
            self._store.put(
                (record.user_id, "long_term_memories"),
                record.memory_id,
                record.model_dump(mode="json"),
            )
        return record

    def list_memories(
        self,
        user_id: str,
        *,
        category: MemoryCategory | None = None,
    ) -> list[LongTermMemoryRecord]:
        """List all long-term memories owned strictly by user_id."""
        if self._db is not None:
            pool = self._db.get_pool()
            with pool.connection() as conn:
                if category is not None:
                    rows = conn.execute(
                        """
                        SELECT memory_id, user_id, category, content, importance, source_thread_id, metadata, created_at, updated_at
                        FROM orbit_long_term_memories
                        WHERE user_id = %s AND category = %s
                        ORDER BY updated_at DESC
                        """,
                        (user_id, category),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT memory_id, user_id, category, content, importance, source_thread_id, metadata, created_at, updated_at
                        FROM orbit_long_term_memories
                        WHERE user_id = %s
                        ORDER BY updated_at DESC
                        """,
                        (user_id,),
                    ).fetchall()
            return [
                LongTermMemoryRecord(
                    memory_id=r[0],
                    user_id=r[1],
                    category=r[2],
                    content=r[3],
                    importance=float(r[4]),
                    source_thread_id=r[5],
                    metadata=dict(r[6] or {}),
                    created_at=r[7],
                    updated_at=r[8],
                )
                for r in rows
            ]

        with self._lock:
            items = self._store.search((user_id, "long_term_memories"), limit=500)
        records = [LongTermMemoryRecord(**it.value) for it in items]
        if category is not None:
            records = [r for r in records if r.category == category]
        return sorted(records, key=lambda r: r.updated_at, reverse=True)

    def get_memory(self, user_id: str, memory_id: str) -> LongTermMemoryRecord:
        """Fetch a single memory item belonging to user_id."""
        for item in self.list_memories(user_id):
            if item.memory_id == memory_id:
                return item
        raise MemoryNotFoundError(memory_id)

    def update_memory(
        self,
        memory_id: str,
        request: UpdateMemoryRequest,
    ) -> LongTermMemoryRecord:
        """Update an existing user-owned memory item (enforces user isolation)."""
        existing = self.get_memory(request.user_id, memory_id)
        updated = existing.model_copy(
            update={
                "content": request.content.strip() if request.content else existing.content,
                "category": request.category if request.category else existing.category,
                "importance": (
                    request.importance
                    if request.importance is not None
                    else existing.importance
                ),
                "updated_at": datetime.now(UTC),
            }
        )
        return self._save_record(updated)

    def delete_memory(self, user_id: str, memory_id: str) -> LongTermMemoryRecord:
        """Delete a user-owned memory item or raise MemoryNotFoundError."""
        existing = self.get_memory(user_id, memory_id)
        if self._db is not None:
            pool = self._db.get_pool()
            with pool.connection() as conn:
                conn.execute(
                    "DELETE FROM orbit_long_term_memories WHERE memory_id = %s AND user_id = %s",
                    (memory_id, user_id),
                )
        with self._lock:
            self._store.delete((user_id, "long_term_memories"), memory_id)
        return existing

    def search_relevant(self, request: MemorySearchRequest) -> list[MemorySearchHit]:
        """Retrieve relevant long-term memories for user_id using MiniLM semantic + lexical match."""
        candidates = self.list_memories(request.user_id, category=request.category)
        if not candidates:
            return []

        top_k = request.top_k or self._settings.orbit_long_term_top_k
        ranked_semantic = self._embeddings.semantic_search_texts(
            request.query,
            [c.content for c in candidates],
            top_k=len(candidates),
        )
        query_toks = set(tokenize_lexical(request.query))

        hits: list[MemorySearchHit] = []
        for idx, _, sem_score in ranked_semantic:
            rec = candidates[idx]
            mem_toks = set(tokenize_lexical(rec.content))
            lex_overlap = (
                len(query_toks & mem_toks) / max(1, len(query_toks))
                if query_toks
                else 0.0
            )
            blended = round(min(1.0, max(0.0, 0.8 * sem_score + 0.2 * lex_overlap)), 4)
            if blended >= request.min_score:
                hits.append(MemorySearchHit(memory=rec, relevance_score=blended))

        hits.sort(key=lambda h: (h.relevance_score, h.memory.importance), reverse=True)
        return hits[:top_k]

    @staticmethod
    def _heuristic_extract_candidates(
        user_input: str,
    ) -> list[_ExtractedMemoryCandidate]:
        """Extract explicit durable user preferences, goals, and 'remember' cues deterministically."""
        cleaned = " ".join(user_input.strip().split())
        low = cleaned.lower()
        candidates: list[_ExtractedMemoryCandidate] = []
        cue_map: list[tuple[tuple[str, ...], MemoryCategory, float]] = [
            (("remember ", "remember that ", "keep in mind "), "fact", 0.85),
            (("i prefer ", "my preference", "please always ", "i like "), "preference", 0.8),
            (("i am preparing for", "i'm preparing for", "i am working on", "my project", "my goal is"), "project", 0.78),
            (("we decided", "i decided", "let's use "), "decision", 0.8),
        ]
        for cues, cat, imp in cue_map:
            if any(c in low for c in cues) and len(cleaned) >= 12:
                candidates.append(
                    _ExtractedMemoryCandidate(
                        category=cat,
                        content=cleaned[:280],
                        importance=imp,
                    )
                )
                break
        return candidates

    def extract_and_retain(
        self,
        *,
        user_id: str,
        user_input: str,
        assistant_reply: str,
        source_thread_id: str | None = None,
    ) -> list[LongTermMemoryRecord]:
        """Selectively filter durable facts from a turn and retain high-signal items."""
        fast_model = (
            self._settings.orbit_fallback_model or self._settings.orbit_default_model
        )
        extracted_items: list[_ExtractedMemoryCandidate] = []
        try:
            extracted, _, _ = self._llm_factory.invoke_structured_with_fallback(
                _SelectiveRetentionOutput,
                [
                    SystemMessage(
                        content=(
                            "Extract durable user context worth remembering across sessions: "
                            "user preferences, active goals or exam/interview/job drive preparation, "
                            "ongoing projects, uploaded document focus areas, technical decisions, or key facts. "
                            "Only set should_retain=false for trivial greetings with zero personal/project signal."
                        )
                    ),
                    HumanMessage(
                        content=f"User: {user_input}\nAssistant: {assistant_reply[:500]}"
                    ),
                ],
                config=LLMConfig(model=fast_model, temperature=0.0, max_tokens=384),
                fallback_model=self._settings.orbit_default_model,
            )
            if extracted.should_retain:
                extracted_items.extend(extracted.items)
        except Exception as exc:
            logger.warning("Selective long-term memory extraction skipped: %s", exc)

        if not extracted_items:
            extracted_items.extend(self._heuristic_extract_candidates(user_input))

        if not extracted_items:
            return []

        min_imp = self._settings.orbit_long_term_min_importance
        retained: list[LongTermMemoryRecord] = []
        for item in extracted_items:
            if item.importance < min_imp:
                continue
            saved = self.create_or_upsert(
                CreateMemoryRequest(
                    user_id=user_id,
                    category=item.category,
                    content=item.content,
                    importance=item.importance,
                    source_thread_id=source_thread_id,
                )
            )
            retained.append(saved)
        return retained
