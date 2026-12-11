"""Stateful conversation management with streaming, sliding windows, and rolling summarization."""

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import RLock
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from backend.core.config import Settings, get_settings
from backend.core.exceptions import (
    LLMInvocationError,
    OrbitError,
    SessionNotFoundError,
    TokenBudgetExceededError,
)
from backend.core.llm_factory import LLMConfig, LLMFactory, extract_short_retry_seconds
from backend.core.logging import get_logger
from backend.core.token_tracker import SessionUsageSummary, TokenEngine
from backend.prompts.roles import SystemRole, get_system_role_prompt
from backend.schemas.chat import TokenUsage
from backend.schemas.conversation import (
    ConversationTurnRequest,
    ConversationTurnResponse,
    CreateSessionRequest,
    SessionDetailResponse,
    SessionSummaryResponse,
    StoredMessage,
    StreamEvent,
    SummarizeResponse,
)
from backend.services.chat_service import _extract_token_usage

logger = get_logger("conversation_manager")

_SUMMARY_INSTRUCTION = (
    "You are a precise conversation summarizer. "
    "Produce a concise, factual summary combining any prior summary and the older "
    "conversation turns below. Preserve key user goals, preferences, constraints, "
    "decisions, named entities, and open tasks. Do not invent facts."
)


@dataclass
class ConversationSession:
    """In-memory session container separating active context from archived history."""

    session_id: str
    user_id: str
    title: str
    role: SystemRole
    custom_system_prompt: str | None
    provider: str
    model: str
    rolling_summary: str | None = None
    active_messages: list[StoredMessage] = field(default_factory=list)
    archived_messages: list[StoredMessage] = field(default_factory=list)
    usage: SessionUsageSummary = field(default_factory=SessionUsageSummary)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class SessionStore:
    """Thread-safe session store partitioned strictly by (user_id, session_id)."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._sessions: dict[tuple[str, str], ConversationSession] = {}

    def put(self, session: ConversationSession) -> None:
        with self._lock:
            self._sessions[(session.user_id, session.session_id)] = session

    def get(self, user_id: str, session_id: str) -> ConversationSession | None:
        with self._lock:
            return self._sessions.get((user_id, session_id))

    def list_for_user(self, user_id: str) -> list[ConversationSession]:
        with self._lock:
            items = [
                sess for (uid, _), sess in self._sessions.items() if uid == user_id
            ]
        return sorted(items, key=lambda s: s.updated_at, reverse=True)

    def delete(self, user_id: str, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop((user_id, session_id), None) is not None


class ConversationManager:
    """Manages multi-turn sessions, streaming, sliding windows, and summarization."""

    def __init__(
        self,
        llm_factory: LLMFactory | None = None,
        token_engine: TokenEngine | None = None,
        session_store: SessionStore | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._token_engine = token_engine or TokenEngine()
        self._store = session_store or SessionStore()
        self._lock = RLock()

    def create_session(
        self,
        request: CreateSessionRequest,
        *,
        session_id: str | None = None,
    ) -> SessionSummaryResponse:
        """Create and register a new user-scoped conversation session."""
        sid = session_id or uuid4().hex[:16]
        provider = (
            request.provider or self._settings.orbit_llm_provider
        ).strip().lower()
        model = request.model or self._settings.orbit_default_model
        title = (request.title or "New Conversation").strip()

        session = ConversationSession(
            session_id=sid,
            user_id=request.user_id,
            title=title,
            role=request.role,
            custom_system_prompt=request.system_prompt,
            provider=provider,
            model=model,
        )
        self._store.put(session)
        logger.info(
            "Created conversation session_id=%s user_id=%s provider=%s model=%s",
            sid,
            request.user_id,
            provider,
            model,
        )
        return self._to_summary(session)

    def get_or_create_session(
        self,
        user_id: str,
        session_id: str,
        *,
        role: SystemRole = SystemRole.ORBIT_ASSISTANT,
        provider: str | None = None,
        model: str | None = None,
    ) -> ConversationSession:
        """Fetch an existing session for user_id or create it if absent."""
        with self._lock:
            existing = self._store.get(user_id, session_id)
            if existing is not None:
                return existing
            self.create_session(
                CreateSessionRequest(
                    user_id=user_id,
                    role=role,
                    provider=provider,
                    model=model,
                ),
                session_id=session_id,
            )
            created = self._store.get(user_id, session_id)
            assert created is not None
            return created

    def list_sessions(self, user_id: str) -> list[SessionSummaryResponse]:
        """List all sessions owned by user_id."""
        return [self._to_summary(s) for s in self._store.list_for_user(user_id)]

    def get_session_detail(self, user_id: str, session_id: str) -> SessionDetailResponse:
        """Inspect active context, archived history, rolling summary, and usage."""
        session = self._require_session(user_id, session_id)
        return SessionDetailResponse(
            **self._to_summary(session).model_dump(),
            rolling_summary=session.rolling_summary,
            active_messages=list(session.active_messages),
            archived_messages=list(session.archived_messages),
        )

    def delete_session(self, user_id: str, session_id: str) -> None:
        """Delete a user-owned session or raise SessionNotFoundError."""
        if not self._store.delete(user_id, session_id):
            raise SessionNotFoundError(session_id)

    def build_context_messages(
        self,
        session: ConversationSession,
        *,
        model_name: str,
        reserved_output_tokens: int,
        max_window_messages: int | None = None,
        context_window_limit: int | None = None,
    ) -> list[BaseMessage]:
        """Construct the LLM prompt messages applying sliding window and context limits.

        Keeps the system prompt + optional single rolling summary intact, then fits
        as many recent messages from `session.active_messages` as allowed by both
        `max_window_messages` and the model's context window.
        """
        base_system = get_system_role_prompt(
            session.role, session.custom_system_prompt
        )
        if session.rolling_summary:
            system_content = (
                f"{base_system}\n\n"
                "<earlier_conversation_summary>\n"
                f"{session.rolling_summary}\n"
                "</earlier_conversation_summary>"
            )
        else:
            system_content = base_system

        system_msg = SystemMessage(content=system_content)
        window_cap = max_window_messages or self._settings.orbit_sliding_window_messages
        effective_window = (
            context_window_limit or self._settings.orbit_context_window_tokens
        )

        candidates = list(session.active_messages[-window_cap:])
        # Ensure we always keep at least the latest user message if present,
        # trimming older messages from the front until the context fits.
        while len(candidates) > 1:
            assembled = [system_msg, *self._stored_to_lc(candidates)]
            fits, _, _ = self._token_engine.check_context_window(
                assembled,
                model_name=model_name,
                reserved_output_tokens=reserved_output_tokens,
                configured_window=effective_window,
            )
            if fits:
                break
            candidates.pop(0)

        return [system_msg, *self._stored_to_lc(candidates)]

    def maybe_summarize(
        self,
        session: ConversationSession,
        *,
        force: bool = False,
        trigger_tokens: int | None = None,
        keep_messages: int | None = None,
    ) -> tuple[bool, int]:
        """Compress older active messages into `rolling_summary` when threshold is met.

        Returns (summarized_flag, number_of_newly_archived_messages).
        """
        keep = (
            keep_messages
            if keep_messages is not None
            else self._settings.orbit_summarization_keep_messages
        )
        trigger = (
            trigger_tokens
            if trigger_tokens is not None
            else self._settings.orbit_summarization_trigger_tokens
        )

        if len(session.active_messages) <= keep:
            return False, 0

        active_lc = self._stored_to_lc(session.active_messages)
        active_tokens = self._token_engine.count_messages_tokens(
            active_lc, session.model
        )

        if not force and active_tokens < trigger:
            return False, 0

        to_summarize = session.active_messages[:-keep]
        retained = session.active_messages[-keep:]
        if not to_summarize:
            return False, 0

        summarizer_model = self._settings.orbit_summarizer_model or session.model

        transcript_lines = [
            f"{m.role.upper()}: {m.content}" for m in to_summarize
        ]
        summary_input_parts = []
        if session.rolling_summary:
            summary_input_parts.append(
                f"Existing summary:\n{session.rolling_summary}"
            )
        summary_input_parts.append(
            "Older turns to fold into summary:\n" + "\n".join(transcript_lines)
        )
        summary_prompt = [
            SystemMessage(content=_SUMMARY_INSTRUCTION),
            HumanMessage(content="\n\n".join(summary_input_parts)),
        ]

        try:
            ai_msg, used_sum_model, _ = self._llm_factory.invoke_with_fallback(
                summary_prompt,
                config=LLMConfig(
                    provider=session.provider,
                    model=summarizer_model,
                    temperature=0.1,
                    max_tokens=512,
                    streaming=False,
                ),
                fallback_model=self._settings.orbit_fallback_model,
            )
            summarizer_model = used_sum_model
        except OrbitError:
            raise
        except Exception as exc:
            logger.exception("Summarization failed for session_id=%s", session.session_id)
            raise LLMInvocationError(session.provider, f"Summarization failed: {exc}") from exc

        new_summary = (
            ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        ).strip()

        usage = _extract_token_usage(ai_msg)
        if usage.total_tokens == 0:
            est_in = self._token_engine.count_messages_tokens(
                summary_prompt, summarizer_model
            )
            est_out = self._token_engine.count_text_tokens(new_summary, summarizer_model)
            usage = TokenUsage(
                input_tokens=est_in,
                output_tokens=est_out,
                total_tokens=est_in + est_out,
            )
        cost = self._token_engine.estimate_cost(
            summarizer_model, usage.input_tokens, usage.output_tokens
        )

        session.rolling_summary = new_summary
        session.archived_messages.extend(to_summarize)
        session.active_messages = list(retained)
        session.usage.record_usage(
            usage.input_tokens,
            usage.output_tokens,
            cost,
            increment_turn=False,
            increment_summary=True,
        )
        session.updated_at = datetime.now(UTC)

        logger.info(
            "Summarized session_id=%s archived=%d retained=%d total_summaries=%d",
            session.session_id,
            len(to_summarize),
            len(retained),
            session.usage.summarization_count,
        )
        return True, len(to_summarize)

    def summarize_session(
        self,
        user_id: str,
        session_id: str,
        *,
        keep_messages: int | None = None,
    ) -> SummarizeResponse:
        """Manually trigger summarization for older turns in a session."""
        session = self._require_session(user_id, session_id)
        with self._lock:
            summarized, archived_added = self.maybe_summarize(
                session, force=True, keep_messages=keep_messages
            )
        return SummarizeResponse(
            session_id=session.session_id,
            user_id=session.user_id,
            summarized=summarized,
            archived_added=archived_added,
            rolling_summary=session.rolling_summary,
            usage=session.usage.model_copy(),
        )

    def stream_turn(
        self,
        session_id: str,
        request: ConversationTurnRequest,
    ) -> Iterator[StreamEvent]:
        """Execute a session turn, streaming delta events and finalizing usage/summary."""
        session = self.get_or_create_session(
            user_id=request.user_id,
            session_id=session_id,
            provider=request.provider,
            model=request.model,
        )
        provider_name = (request.provider or session.provider).strip().lower()
        model_name = request.model or session.model
        reserved_output = request.max_tokens or self._settings.orbit_default_max_tokens

        self._enforce_session_budget(session)

        user_tokens = self._token_engine.count_text_tokens(
            request.message, model_name
        )
        user_msg = StoredMessage(
            role="user",
            content=request.message,
            token_count=user_tokens,
        )
        with self._lock:
            session.active_messages.append(user_msg)
            session.updated_at = datetime.now(UTC)
            prompt_messages = self.build_context_messages(
                session,
                model_name=model_name,
                reserved_output_tokens=reserved_output,
            )

        yield StreamEvent(
            event="meta",
            data={
                "session_id": session.session_id,
                "user_id": session.user_id,
                "provider": provider_name,
                "model": model_name,
                "encoding": self._token_engine.select_encoding_name(model_name),
                "prompt_messages": len(prompt_messages),
            },
        )

        candidate_models = [
            m for m, _ in self._llm_factory.get_candidate_models(
                model_name, self._settings.orbit_fallback_model
            )
        ]

        chunks_text: list[str] = []
        observed_usage = TokenUsage()
        actual_model_used = model_name
        last_exc: Exception | None = None

        for cand_model in candidate_models:
            llm = self._llm_factory.create_chat_model(
                LLMConfig(
                    provider=provider_name,
                    model=cand_model,
                    temperature=request.temperature,
                    max_tokens=reserved_output,
                    streaming=True,
                )
            )
            for attempt in range(2):
                try:
                    for chunk in llm.stream(prompt_messages):
                        text_delta = (
                            chunk.content
                            if isinstance(chunk.content, str)
                            else str(chunk.content or "")
                        )
                        if text_delta:
                            chunks_text.append(text_delta)
                            yield StreamEvent(event="delta", data={"content": text_delta})

                        chunk_usage = getattr(chunk, "usage_metadata", None)
                        if isinstance(chunk_usage, dict):
                            observed_usage = TokenUsage(
                                input_tokens=int(chunk_usage.get("input_tokens", 0) or 0),
                                output_tokens=int(chunk_usage.get("output_tokens", 0) or 0),
                                total_tokens=int(chunk_usage.get("total_tokens", 0) or 0),
                            )
                    actual_model_used = cand_model
                    last_exc = None
                    break
                except OrbitError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    short_wait = (
                        extract_short_retry_seconds(exc)
                        if attempt == 0 and not chunks_text
                        else None
                    )
                    if short_wait is not None:
                        time.sleep(short_wait)
                        continue
                    logger.warning(
                        "Streaming failed on model=%s session_id=%s: %s",
                        cand_model,
                        session.session_id,
                        exc,
                    )
                    break
            if last_exc is None or chunks_text:
                break

        if last_exc is not None:
            logger.exception(
                "Streaming failed across candidates session_id=%s provider=%s",
                session.session_id,
                provider_name,
            )
            yield StreamEvent(
                event="error",
                data={"code": "llm_invocation_failed", "message": str(last_exc)},
            )
            raise LLMInvocationError(provider_name, str(last_exc)) from last_exc

        model_name = actual_model_used

        full_reply = "".join(chunks_text)
        if observed_usage.total_tokens == 0:
            est_in = self._token_engine.count_messages_tokens(
                prompt_messages, model_name
            )
            est_out = self._token_engine.count_text_tokens(full_reply, model_name)
            observed_usage = TokenUsage(
                input_tokens=est_in,
                output_tokens=est_out,
                total_tokens=est_in + est_out,
            )

        turn_cost = self._token_engine.estimate_cost(
            model_name, observed_usage.input_tokens, observed_usage.output_tokens
        )

        assistant_msg = StoredMessage(
            role="assistant",
            content=full_reply,
            token_count=observed_usage.output_tokens,
        )

        with self._lock:
            session.active_messages.append(assistant_msg)
            session.usage.record_usage(
                observed_usage.input_tokens,
                observed_usage.output_tokens,
                turn_cost,
                increment_turn=True,
            )
            session.updated_at = datetime.now(UTC)
            summarized, _ = self.maybe_summarize(session)

        yield StreamEvent(
            event="done",
            data={
                "session_id": session.session_id,
                "user_id": session.user_id,
                "reply": full_reply,
                "provider": provider_name,
                "model": model_name,
                "role": session.role.value,
                "turn_usage": observed_usage.model_dump(),
                "turn_cost_usd": turn_cost,
                "session_usage": session.usage.model_dump(),
                "summarized": summarized,
                "active_message_count": len(session.active_messages),
                "archived_message_count": len(session.archived_messages),
            },
        )

    def run_turn(
        self,
        session_id: str,
        request: ConversationTurnRequest,
    ) -> ConversationTurnResponse:
        """Execute a complete non-streaming session turn via stream_turn lifecycle."""
        final_payload: dict | None = None
        for event in self.stream_turn(session_id, request):
            if event.event == "done":
                final_payload = event.data

        assert final_payload is not None
        return ConversationTurnResponse(
            session_id=final_payload["session_id"],
            user_id=final_payload["user_id"],
            reply=final_payload["reply"],
            provider=final_payload["provider"],
            model=final_payload["model"],
            role=SystemRole(final_payload["role"]),
            turn_usage=TokenUsage(**final_payload["turn_usage"]),
            turn_cost_usd=final_payload["turn_cost_usd"],
            session_usage=SessionUsageSummary(**final_payload["session_usage"]),
            summarized=final_payload["summarized"],
            active_message_count=final_payload["active_message_count"],
            archived_message_count=final_payload["archived_message_count"],
        )

    def run_cli_loop(
        self,
        *,
        user_id: str = "cli_user",
        session_id: str | None = None,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> SessionDetailResponse:
        """Interactive terminal conversation loop supporting exit ('/q') and summary ('/summary')."""
        sid = session_id or f"cli-{uuid4().hex[:8]}"
        self.get_or_create_session(user_id=user_id, session_id=sid)
        while True:
            raw = input_fn(f"({sid}) You: ").strip()
            if raw.lower() in {"q", "/q", "exit", "quit"}:
                break
            if raw == "/summary":
                res = self.summarize_session(user_id, sid)
                output_fn(f"[Summary]: {res.rolling_summary or 'Nothing to summarize yet.'}")
                continue
            if not raw:
                continue
            resp = self.run_turn(
                sid, ConversationTurnRequest(user_id=user_id, message=raw)
            )
            output_fn(f"ORBIT: {resp.reply}")
        return self.get_session_detail(user_id, sid)

    def _enforce_session_budget(self, session: ConversationSession) -> None:
        budget = self._settings.orbit_session_token_budget
        if budget > 0 and session.usage.total_tokens >= budget:
            raise TokenBudgetExceededError(
                f"Session '{session.session_id}' reached token budget ({session.usage.total_tokens}/{budget})."
            )

    def _require_session(self, user_id: str, session_id: str) -> ConversationSession:
        session = self._store.get(user_id, session_id)
        if session is None:
            raise SessionNotFoundError(session_id)
        return session

    @staticmethod
    def _stored_to_lc(messages: list[StoredMessage]) -> list[BaseMessage]:
        converted: list[BaseMessage] = []
        for item in messages:
            if item.role == "user":
                converted.append(HumanMessage(content=item.content))
            else:
                converted.append(AIMessage(content=item.content))
        return converted

    @staticmethod
    def _to_summary(session: ConversationSession) -> SessionSummaryResponse:
        return SessionSummaryResponse(
            session_id=session.session_id,
            user_id=session.user_id,
            title=session.title,
            role=session.role,
            provider=session.provider,
            model=session.model,
            active_message_count=len(session.active_messages),
            archived_message_count=len(session.archived_messages),
            has_summary=bool(session.rolling_summary),
            usage=session.usage.model_copy(),
            updated_at=session.updated_at,
        )
