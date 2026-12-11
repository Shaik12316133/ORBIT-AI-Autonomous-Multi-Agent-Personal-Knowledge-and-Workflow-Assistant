"""Unified state memory integrating CheckpointerFactory, ThreadManager, and LongTermMemoryManager."""

from datetime import UTC, datetime
from threading import RLock
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from backend.core.config import Settings, get_settings
from backend.core.llm_factory import LLMFactory
from backend.core.logging import get_logger
from backend.database.postgres import PostgresDatabaseManager
from backend.memory.checkpointer import CheckpointerFactory, PersistenceBackend
from backend.memory.long_term_store import LongTermMemoryManager
from backend.memory.thread_manager import ThreadManager
from backend.rag.embeddings import EmbeddingService
from backend.schemas.memory import (
    CreateMemoryRequest,
    LongTermMemoryRecord,
    MemorySearchRequest,
)

logger = get_logger("state_memory")


class UserMemoryProfile(BaseModel):
    """Structured snapshot of a user's cross-thread long-term memories."""

    user_id: str
    preferences: list[str] = Field(default_factory=list)
    active_projects: list[str] = Field(default_factory=list)
    key_decisions: list[str] = Field(default_factory=list)
    remembered_facts: list[str] = Field(default_factory=list)
    recent_objectives: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class UniversalStateMemory:
    """Facade combining thread checkpointing, thread switching, and long-term user memory."""

    def __init__(
        self,
        *,
        backend: PersistenceBackend | None = None,
        db_manager: PostgresDatabaseManager | None = None,
        store: BaseStore | None = None,
        llm_factory: LLMFactory | None = None,
        embedding_service: EmbeddingService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._factory = CheckpointerFactory(
            backend=backend,
            db_manager=db_manager,
            settings=self._settings,
        )
        self._checkpointer: BaseCheckpointSaver = self._factory.create_checkpointer()
        self._store: BaseStore = store or self._factory.create_store()
        self._threads = ThreadManager(
            db_manager=self._factory.db_manager,
            llm_factory=self._llm_factory,
            settings=self._settings,
        )
        self._long_term = LongTermMemoryManager(
            db_manager=self._factory.db_manager,
            store=self._store,
            llm_factory=self._llm_factory,
            embedding_service=embedding_service,
            settings=self._settings,
        )
        self._lock = RLock()
        self._objectives_by_user: dict[str, list[str]] = {}

    @property
    def backend(self) -> PersistenceBackend:
        return self._factory.backend

    @property
    def db_manager(self) -> PostgresDatabaseManager | None:
        return self._factory.db_manager

    @property
    def checkpointer(self) -> BaseCheckpointSaver:
        return self._checkpointer

    @property
    def store(self) -> BaseStore:
        return self._store

    @property
    def threads(self) -> ThreadManager:
        return self._threads

    @property
    def long_term(self) -> LongTermMemoryManager:
        return self._long_term

    @staticmethod
    def build_thread_id(user_id: str, session_id: str) -> str:
        return f"{user_id}:{session_id}"

    def get_profile(self, user_id: str) -> UserMemoryProfile:
        """Assemble a UserMemoryProfile snapshot from persisted long-term memories."""
        items = self._long_term.list_memories(user_id)
        prefs: list[str] = []
        projs: list[str] = []
        decs: list[str] = []
        facts: list[str] = []
        tasks: list[str] = []
        latest_ts = datetime.now(UTC)

        for item in items:
            if item.category == "preference":
                prefs.append(item.content)
            elif item.category == "project":
                projs.append(item.content)
            elif item.category == "decision":
                decs.append(item.content)
            elif item.category == "task":
                tasks.append(item.content)
            else:
                facts.append(item.content)
            if item.updated_at > latest_ts:
                latest_ts = item.updated_at

        with self._lock:
            objectives = list(self._objectives_by_user.get(user_id, []))

        return UserMemoryProfile(
            user_id=user_id,
            preferences=prefs,
            active_projects=projs,
            key_decisions=decs,
            remembered_facts=facts,
            recent_objectives=objectives or tasks,
            updated_at=latest_ts,
        )

    def format_memory_context(
        self,
        user_id: str,
        *,
        query: str | None = None,
    ) -> dict[str, Any]:
        """Build memory context dict, including relevant retrieved long-term memories."""
        profile = self.get_profile(user_id)
        data = profile.model_dump(mode="json")
        if query:
            hits = self._long_term.search_relevant(
                MemorySearchRequest(user_id=user_id, query=query, top_k=5)
            )
            data["relevant_memories"] = [
                {
                    "category": h.memory.category,
                    "content": h.memory.content,
                    "relevance_score": h.relevance_score,
                }
                for h in hits
            ]
        return data

    def extract_and_update(
        self,
        *,
        user_id: str,
        user_input: str,
        objective: str,
        assistant_reply: str,
        session_id: str | None = None,
        thread_title: str | None = None,
    ) -> UserMemoryProfile:
        """Selectively persist durable facts and touch thread metadata."""
        thread_id = (
            self.build_thread_id(user_id, session_id) if session_id else None
        )
        if objective:
            with self._lock:
                existing = self._objectives_by_user.setdefault(user_id, [])
                if objective not in existing:
                    existing.append(objective)
                    self._objectives_by_user[user_id] = existing[-10:]

        if session_id:
            self._threads.upsert_thread(
                user_id=user_id,
                session_id=session_id,
                title=thread_title,
                activate=True,
            )

        self._long_term.extract_and_retain(
            user_id=user_id,
            user_input=user_input,
            assistant_reply=assistant_reply,
            source_thread_id=thread_id,
        )
        return self.get_profile(user_id)

    def save_explicit_fact(
        self,
        *,
        user_id: str,
        category: str,
        content: str,
        importance: float = 0.8,
        source_thread_id: str | None = None,
    ) -> LongTermMemoryRecord:
        return self._long_term.create_or_upsert(
            CreateMemoryRequest(
                user_id=user_id,
                category=category,  # type: ignore[arg-type]
                content=content,
                importance=importance,
                source_thread_id=source_thread_id,
            )
        )
