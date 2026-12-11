"""Thread lifecycle, conversation switching, and persisted message retrieval."""

from datetime import UTC, datetime
from threading import RLock
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

from backend.core.config import Settings, get_settings
from backend.core.exceptions import SessionNotFoundError
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.logging import get_logger
from backend.database.postgres import PostgresDatabaseManager
from backend.schemas.memory import (
    ThreadHistoryMessage,
    ThreadHistoryResponse,
    ThreadRecord,
)

logger = get_logger("thread_manager")


class ThreadManager:
    """Manages user-scoped threads, active thread switching, and checkpoint history reads."""

    def __init__(
        self,
        *,
        db_manager: PostgresDatabaseManager | None = None,
        llm_factory: LLMFactory | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._db = db_manager
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._lock = RLock()
        self._memory_threads: dict[tuple[str, str], ThreadRecord] = {}
        if self._db is not None:
            self._db.ensure_schema()

    @staticmethod
    def build_thread_id(user_id: str, session_id: str) -> str:
        return f"{user_id}:{session_id}"

    @staticmethod
    def _merge_title(existing_title: str, incoming_title: str | None) -> str:
        """Preserve custom titles while upgrading default 'Session ...' placeholders."""
        cleaned = (incoming_title or "").strip()
        existing = (existing_title or "").strip()
        if cleaned and (not existing or existing.lower().startswith("session ")):
            return cleaned
        return existing or cleaned or "New chat"

    def upsert_thread(
        self,
        *,
        user_id: str,
        session_id: str,
        title: str | None = None,
        summary: str | None = None,
        message_count: int | None = None,
        activate: bool = True,
    ) -> ThreadRecord:
        """Create or update thread metadata cleanly under user_id ownership."""
        thread_id = self.build_thread_id(user_id, session_id)
        now = datetime.now(UTC)

        if self._db is not None:
            pool = self._db.get_pool()
            with pool.connection() as conn:
                if activate:
                    conn.execute(
                        "UPDATE orbit_threads SET is_active = FALSE WHERE user_id = %s",
                        (user_id,),
                    )
                existing = conn.execute(
                    "SELECT title, summary, message_count, created_at FROM orbit_threads WHERE thread_id = %s AND user_id = %s",
                    (thread_id, user_id),
                ).fetchone()
                if existing is None:
                    resolved_title = (title or f"Session {session_id}").strip()
                    resolved_count = message_count or 0
                    conn.execute(
                        """
                        INSERT INTO orbit_threads
                        (thread_id, user_id, session_id, title, is_active, summary, message_count, created_at, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            thread_id,
                            user_id,
                            session_id,
                            resolved_title,
                            activate,
                            summary,
                            resolved_count,
                            now,
                            now,
                        ),
                    )
                    created_at = now
                    resolved_summary = summary
                else:
                    resolved_title = self._merge_title(existing[0], title)
                    resolved_summary = summary if summary is not None else existing[1]
                    resolved_count = (
                        message_count if message_count is not None else int(existing[2])
                    )
                    created_at = existing[3]
                    conn.execute(
                        """
                        UPDATE orbit_threads
                        SET title = %s, is_active = %s, summary = %s, message_count = %s, updated_at = %s
                        WHERE thread_id = %s AND user_id = %s
                        """,
                        (
                            resolved_title,
                            activate,
                            resolved_summary,
                            resolved_count,
                            now,
                            thread_id,
                            user_id,
                        ),
                    )
                return ThreadRecord(
                    thread_id=thread_id,
                    user_id=user_id,
                    session_id=session_id,
                    title=resolved_title,
                    is_active=activate,
                    summary=resolved_summary,
                    message_count=resolved_count,
                    created_at=created_at,
                    updated_at=now,
                )

        with self._lock:
            if activate:
                for (uid, sid), rec in list(self._memory_threads.items()):
                    if uid == user_id and rec.is_active:
                        self._memory_threads[(uid, sid)] = rec.model_copy(
                            update={"is_active": False}
                        )
            existing_rec = self._memory_threads.get((user_id, session_id))
            if existing_rec is None:
                rec = ThreadRecord(
                    thread_id=thread_id,
                    user_id=user_id,
                    session_id=session_id,
                    title=(title or f"Session {session_id}").strip(),
                    is_active=activate,
                    summary=summary,
                    message_count=message_count or 0,
                    created_at=now,
                    updated_at=now,
                )
            else:
                rec = existing_rec.model_copy(
                    update={
                        "title": self._merge_title(existing_rec.title, title),
                        "is_active": activate,
                        "summary": summary if summary is not None else existing_rec.summary,
                        "message_count": (
                            message_count
                            if message_count is not None
                            else existing_rec.message_count
                        ),
                        "updated_at": now,
                    }
                )
            self._memory_threads[(user_id, session_id)] = rec
            return rec

    def list_threads(self, user_id: str) -> list[ThreadRecord]:
        """List all persisted threads owned by user_id sorted newest first."""
        if self._db is not None:
            pool = self._db.get_pool()
            with pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT thread_id, user_id, session_id, title, is_active, summary, message_count, created_at, updated_at
                    FROM orbit_threads
                    WHERE user_id = %s
                    ORDER BY updated_at DESC
                    """,
                    (user_id,),
                ).fetchall()
            return [
                ThreadRecord(
                    thread_id=r[0],
                    user_id=r[1],
                    session_id=r[2],
                    title=r[3],
                    is_active=bool(r[4]),
                    summary=r[5],
                    message_count=int(r[6]),
                    created_at=r[7],
                    updated_at=r[8],
                )
                for r in rows
            ]

        with self._lock:
            items = [
                rec for (uid, _), rec in self._memory_threads.items() if uid == user_id
            ]
        return sorted(items, key=lambda r: r.updated_at, reverse=True)

    def get_thread(self, user_id: str, session_id: str) -> ThreadRecord:
        """Fetch a single thread owned by user_id or raise SessionNotFoundError."""
        thread_id = self.build_thread_id(user_id, session_id)
        if self._db is not None:
            pool = self._db.get_pool()
            with pool.connection() as conn:
                r = conn.execute(
                    """
                    SELECT thread_id, user_id, session_id, title, is_active, summary, message_count, created_at, updated_at
                    FROM orbit_threads
                    WHERE thread_id = %s AND user_id = %s
                    """,
                    (thread_id, user_id),
                ).fetchone()
            if r is None:
                raise SessionNotFoundError(session_id)
            return ThreadRecord(
                thread_id=r[0],
                user_id=r[1],
                session_id=r[2],
                title=r[3],
                is_active=bool(r[4]),
                summary=r[5],
                message_count=int(r[6]),
                created_at=r[7],
                updated_at=r[8],
            )

        with self._lock:
            rec = self._memory_threads.get((user_id, session_id))
        if rec is None:
            raise SessionNotFoundError(session_id)
        return rec

    def switch_active_thread(self, user_id: str, session_id: str) -> ThreadRecord:
        """Verify thread ownership and switch user's active conversation thread."""
        existing = self.get_thread(user_id, session_id)
        return self.upsert_thread(
            user_id=user_id,
            session_id=session_id,
            title=existing.title,
            activate=True,
        )

    def get_thread_history(
        self,
        user_id: str,
        session_id: str,
        *,
        checkpointer: BaseCheckpointSaver,
    ) -> ThreadHistoryResponse:
        """Retrieve persisted messages for a user-owned thread from the LangGraph checkpointer."""
        record = self.get_thread(user_id, session_id)
        raw_msgs = self._read_checkpoint_messages(record.thread_id, checkpointer)
        formatted = [
            ThreadHistoryMessage(
                role=getattr(m, "type", "unknown"),
                content=m.content if isinstance(m.content, str) else str(m.content),
            )
            for m in raw_msgs
        ]
        return ThreadHistoryResponse(thread=record, messages=formatted)

    def summarize_thread(
        self,
        user_id: str,
        session_id: str,
        *,
        checkpointer: BaseCheckpointSaver,
    ) -> ThreadRecord:
        """Compress persisted thread messages into a durable rolling thread summary."""
        history = self.get_thread_history(user_id, session_id, checkpointer=checkpointer)
        if not history.messages:
            return history.thread

        transcript = "\n".join(
            f"{m.role.upper()}: {m.content}" for m in history.messages[-20:]
        )
        prior = f"Prior summary:\n{history.thread.summary}\n\n" if history.thread.summary else ""
        ai_msg, _, _ = self._llm_factory.invoke_with_fallback(
            [
                SystemMessage(
                    content=(
                        "Summarize this conversation thread concisely, preserving goals, "
                        "key facts, decisions, and unresolved action items."
                    )
                ),
                HumanMessage(content=f"{prior}Messages:\n{transcript}"),
            ],
            config=LLMConfig(
                model=self._settings.orbit_summarizer_model or self._settings.orbit_fallback_model,
                temperature=0.1,
                max_tokens=512,
            ),
            fallback_model=self._settings.orbit_default_model,
        )
        summary_text = (
            ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        ).strip()
        return self.upsert_thread(
            user_id=user_id,
            session_id=session_id,
            summary=summary_text,
            message_count=len(history.messages),
            activate=history.thread.is_active,
        )

    def delete_thread(
        self,
        user_id: str,
        session_id: str,
        *,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        """Delete a user-owned thread and its persisted LangGraph checkpoints."""
        record = self.get_thread(user_id, session_id)
        if self._db is not None:
            pool = self._db.get_pool()
            with pool.connection() as conn:
                conn.execute(
                    "DELETE FROM orbit_threads WHERE thread_id = %s AND user_id = %s",
                    (record.thread_id, user_id),
                )
                for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    conn.execute(
                        f"DELETE FROM {table} WHERE thread_id = %s",  # noqa: S608
                        (record.thread_id,),
                    )
            return

        with self._lock:
            self._memory_threads.pop((user_id, session_id), None)
        if checkpointer is not None and hasattr(checkpointer, "delete_thread"):
            checkpointer.delete_thread(record.thread_id)

    @staticmethod
    def _read_checkpoint_messages(
        thread_id: str, checkpointer: BaseCheckpointSaver
    ) -> list[BaseMessage]:
        tup = checkpointer.get_tuple({"configurable": {"thread_id": thread_id}})
        if tup is None:
            return []
        channel_values: dict[str, Any] = tup.checkpoint.get("channel_values", {})
        msgs = channel_values.get("messages", [])
        return [m for m in msgs if isinstance(m, BaseMessage)]
