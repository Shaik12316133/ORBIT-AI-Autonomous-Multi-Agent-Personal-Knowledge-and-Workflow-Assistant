"""Checkpointer and Store factory supporting InMemory (dev/test) and PostgreSQL (prod)."""

from typing import Literal

from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore

from backend.core.config import Settings, get_settings
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.logging import get_logger
from backend.database.postgres import PostgresDatabaseManager

logger = get_logger("checkpointer")

PersistenceBackend = Literal["memory", "postgres"]


class CheckpointerFactory:
    """Creates LangGraph checkpointers, stores, and summarization middleware."""

    def __init__(
        self,
        *,
        backend: PersistenceBackend | None = None,
        db_manager: PostgresDatabaseManager | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        if backend is not None:
            self._backend: PersistenceBackend = backend
        elif (
            self._settings.orbit_persistence_backend == "postgres"
            and self._settings.database_url
            and self._settings.database_url.get_secret_value().strip()
        ):
            self._backend = "postgres"
        else:
            self._backend = "memory"

        self._db_manager = db_manager
        if self._backend == "postgres" and self._db_manager is None:
            self._db_manager = PostgresDatabaseManager(settings=self._settings)

    @property
    def backend(self) -> PersistenceBackend:
        return self._backend

    @property
    def db_manager(self) -> PostgresDatabaseManager | None:
        return self._db_manager

    def create_checkpointer(self) -> BaseCheckpointSaver:
        """Create and initialize the configured LangGraph checkpointer."""
        if self._backend == "postgres":
            assert self._db_manager is not None
            self._db_manager.ensure_schema()
            pool = self._db_manager.get_pool()
            saver = PostgresSaver(pool)
            saver.setup()
            logger.info("Initialized LangGraph PostgresSaver checkpointer.")
            return saver

        logger.info("Initialized LangGraph InMemorySaver checkpointer.")
        return InMemorySaver()

    def create_store(self) -> BaseStore:
        """Create and initialize the configured LangGraph BaseStore."""
        if self._backend == "postgres":
            assert self._db_manager is not None
            self._db_manager.ensure_schema()
            pool = self._db_manager.get_pool()
            store = PostgresStore(pool)
            store.setup()
            logger.info("Initialized LangGraph PostgresStore.")
            return store

        logger.info("Initialized LangGraph InMemoryStore.")
        return InMemoryStore()

    @staticmethod
    def build_summarization_middleware(
        *,
        llm_factory: LLMFactory | None = None,
        settings: Settings | None = None,
        trigger_tokens: int | None = None,
        keep_messages: int | None = None,
    ) -> SummarizationMiddleware:
        """Build configurable LangChain SummarizationMiddleware for agent threads."""
        cfg = settings or get_settings()
        factory = llm_factory or LLMFactory(cfg)
        model_name = cfg.orbit_summarizer_model or cfg.orbit_fallback_model
        llm = factory.create_chat_model(
            LLMConfig(model=model_name, temperature=0.1, max_tokens=512)
        )
        return SummarizationMiddleware(
            model=llm,
            trigger=("tokens", trigger_tokens or cfg.orbit_summarization_trigger_tokens),
            keep=("messages", keep_messages or cfg.orbit_summarization_keep_messages),
        )
