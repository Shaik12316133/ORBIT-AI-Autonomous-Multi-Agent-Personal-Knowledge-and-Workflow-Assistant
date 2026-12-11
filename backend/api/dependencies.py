"""FastAPI dependency injection helpers."""

from functools import lru_cache

from backend.agents import (
    ActionAgent,
    BaseSpecialistAgent,
    ContentAgent,
    KnowledgeAgent,
    ResearchAgent,
)
from backend.connectors import ConnectorService, ConnectorStore
from backend.core.config import Settings, get_settings
from backend.core.llm_factory import LLMFactory
from backend.core.token_tracker import TokenEngine
from backend.graphs.content_graph import ArticleWritingWorkflow
from backend.graphs.main_graph import OrbitMultiAgentWorkflow
from backend.graphs.mvp_orchestrator import OrbitMVPOrchestrator
from backend.memory.state_memory import UniversalStateMemory
from backend.middleware.pipeline import MiddlewarePipeline
from backend.middleware.telemetry import ExecutionTelemetryStore
from backend.prompts.templates import PromptRegistry
from backend.rag.embeddings import EmbeddingService
from backend.rag.retrieval import RAGService
from backend.rag.vectorstore import KnowledgeVectorStore
from backend.services.chat_service import ChatService
from backend.services.conversation_manager import ConversationManager, SessionStore
from backend.services.input_processor import InputProcessingService
from backend.services.mcp_client import ORBITMCPClient
from backend.services.workspace_store import WorkspaceArtifactStore
from backend.tools.action_tools import ActionStore


@lru_cache(maxsize=1)
def get_llm_factory() -> LLMFactory:
    """Provide a cached LLMFactory singleton."""
    return LLMFactory(get_settings())


@lru_cache(maxsize=1)
def get_prompt_registry() -> PromptRegistry:
    """Provide a cached PromptRegistry singleton."""
    return PromptRegistry()


@lru_cache(maxsize=1)
def get_token_engine() -> TokenEngine:
    """Provide a cached TokenEngine singleton."""
    return TokenEngine()


@lru_cache(maxsize=1)
def get_session_store() -> SessionStore:
    """Provide a cached SessionStore singleton."""
    return SessionStore()


def get_chat_service() -> ChatService:
    """Provide a ChatService wired with cached dependencies."""
    return ChatService(
        llm_factory=get_llm_factory(),
        prompt_registry=get_prompt_registry(),
        settings=get_settings(),
    )


def get_conversation_manager() -> ConversationManager:
    """Provide a ConversationManager wired with cached dependencies."""
    return ConversationManager(
        llm_factory=get_llm_factory(),
        token_engine=get_token_engine(),
        session_store=get_session_store(),
        settings=get_settings(),
    )


def get_input_processing_service() -> InputProcessingService:
    """Provide an InputProcessingService wired with cached dependencies."""
    return InputProcessingService(
        settings=get_settings(),
        llm_factory=get_llm_factory(),
    )


@lru_cache(maxsize=1)
def get_universal_state_memory() -> UniversalStateMemory:
    """Provide a cached UniversalStateMemory singleton."""
    return UniversalStateMemory(
        llm_factory=get_llm_factory(),
        embedding_service=get_embedding_service(),
        settings=get_settings(),
    )


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Provide a cached EmbeddingService singleton."""
    return EmbeddingService(get_settings())


@lru_cache(maxsize=1)
def get_vectorstore() -> KnowledgeVectorStore:
    """Provide a cached KnowledgeVectorStore singleton (Neon pgvector when Postgres active, else Chroma)."""
    db_mgr = get_universal_state_memory().db_manager
    return KnowledgeVectorStore(
        embedding_service=get_embedding_service(),
        settings=get_settings(),
        db_manager=db_mgr,
    )


def get_rag_service() -> RAGService:
    """Provide a RAGService wired with cached dependencies."""
    return RAGService(
        settings=get_settings(),
        llm_factory=get_llm_factory(),
        embedding_service=get_embedding_service(),
        vectorstore=get_vectorstore(),
    )


@lru_cache(maxsize=1)
def get_action_store() -> ActionStore:
    """Provide a cached ActionStore singleton for tasks, drafts, and approvals."""
    return ActionStore()


@lru_cache(maxsize=1)
def get_connector_store() -> ConnectorStore:
    """Provide a cached PostgreSQL-backed ConnectorStore singleton."""
    db_mgr = get_universal_state_memory().db_manager
    return ConnectorStore(db_manager=db_mgr)


@lru_cache(maxsize=1)
def get_connector_service() -> ConnectorService:
    """Provide a cached ConnectorService wired with persistent store and approval queue."""
    return ConnectorService(
        store=get_connector_store(),
        action_store=get_action_store(),
    )


@lru_cache(maxsize=1)
def get_middleware_pipeline() -> MiddlewarePipeline:
    """Provide a cached, configurable MiddlewarePipeline with persistent PostgreSQL telemetry."""
    db_mgr = get_universal_state_memory().db_manager
    return MiddlewarePipeline(
        settings=get_settings(),
        llm_factory=get_llm_factory(),
        token_engine=get_token_engine(),
        telemetry=ExecutionTelemetryStore(db_manager=db_mgr),
    )


def get_specialist_agents() -> dict[str, BaseSpecialistAgent]:
    """Provide the registry of Phase 5 specialist tool-using agents."""
    settings = get_settings()
    llm_factory = get_llm_factory()
    mw = get_middleware_pipeline()
    return {
        "knowledge_agent": KnowledgeAgent(
            rag_service=get_rag_service(),
            settings=settings,
            llm_factory=llm_factory,
            middleware=mw,
        ),
        "research_agent": ResearchAgent(
            settings=settings,
            llm_factory=llm_factory,
            middleware=mw,
        ),
        "action_agent": ActionAgent(
            action_store=get_action_store(),
            connector_service=get_connector_service(),
            settings=settings,
            llm_factory=llm_factory,
            middleware=mw,
        ),
        "content_agent": ContentAgent(
            settings=settings,
            llm_factory=llm_factory,
            middleware=mw,
            prompt_registry=get_prompt_registry(),
            article_workflow=get_article_workflow(),
        ),
    }


@lru_cache(maxsize=1)
def get_article_workflow() -> ArticleWritingWorkflow:
    """Provide a cached Phase 9 ArticleWritingWorkflow singleton."""
    return ArticleWritingWorkflow(
        settings=get_settings(),
        llm_factory=get_llm_factory(),
        prompt_registry=get_prompt_registry(),
        middleware=get_middleware_pipeline(),
    )


@lru_cache(maxsize=1)
def get_mvp_orchestrator() -> OrbitMVPOrchestrator:
    """Provide a cached OrbitMVPOrchestrator singleton preserving checkpoint & store state."""
    return OrbitMVPOrchestrator(
        settings=get_settings(),
        llm_factory=get_llm_factory(),
        state_memory=get_universal_state_memory(),
        rag_service=get_rag_service(),
    )


@lru_cache(maxsize=1)
def get_multi_agent_workflow() -> OrbitMultiAgentWorkflow:
    """Provide a cached OrbitMultiAgentWorkflow singleton for Phase 6 orchestration."""
    return OrbitMultiAgentWorkflow(
        settings=get_settings(),
        llm_factory=get_llm_factory(),
        state_memory=get_universal_state_memory(),
        rag_service=get_rag_service(),
        action_store=get_action_store(),
        connector_service=get_connector_service(),
        middleware=get_middleware_pipeline(),
    )


@lru_cache(maxsize=1)
def get_mcp_client() -> ORBITMCPClient:
    """Provide a cached ORBITMCPClient wired with live shared Knowledge, Research, Task, and Connector servers."""
    return ORBITMCPClient.create_default(
        settings=get_settings(),
        rag_service=get_rag_service(),
        action_store=get_action_store(),
        connector_service=get_connector_service(),
        transport="in_process",
    )


@lru_cache(maxsize=1)
def get_workspace_store() -> WorkspaceArtifactStore:
    """Provide a cached WorkspaceArtifactStore for saved reports and articles."""
    return WorkspaceArtifactStore()


def get_app_settings() -> Settings:
    """Provide cached Settings instance."""
    return get_settings()
