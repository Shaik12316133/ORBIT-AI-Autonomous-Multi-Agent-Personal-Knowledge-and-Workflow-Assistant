"""KnowledgeAgent: specialist agent for user-isolated RAG and document search."""

from langchain_core.tools import StructuredTool

from backend.agents.base import BaseSpecialistAgent
from backend.core.config import Settings
from backend.core.llm_factory import LLMFactory
from backend.middleware.pipeline import MiddlewarePipeline
from backend.rag.retrieval import RAGService
from backend.services.mcp_client import ORBITMCPClient
from backend.tools.base import ToolExecutionTracker
from backend.tools.knowledge_tools import create_knowledge_tools


class KnowledgeAgent(BaseSpecialistAgent):
    """Specialist agent answering questions grounded in uploaded documents via RAG."""

    name = "knowledge_agent"
    purpose = "Document search, hybrid RAG retrieval, grounded answering, and page-level citations."
    system_instructions = (
        "You are ORBIT's Knowledge Agent for uploaded user documents.\n"
        "- Check `Context` (`uploaded_documents`) or call `list_user_documents` first.\n"
        "- For targeted questions, use `search_user_documents` (`top_k=3`) directly and synthesize cleanly without calling `query_knowledge_base`.\n"
        "- For full-document reviews (e.g., analyzing a CV/resume or comparing files), call `read_document_content` (at most once per needed file).\n"
        "- Cite documents naturally like *(Resume.pdf, Page 1)* — NEVER output tool names, chunk IDs, or `†0】`."
    )
    default_temperature = 0.1

    def __init__(
        self,
        *,
        rag_service: RAGService | None = None,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
        middleware: MiddlewarePipeline | None = None,
        mcp_client: ORBITMCPClient | None = None,
    ) -> None:
        super().__init__(settings=settings, llm_factory=llm_factory, middleware=middleware)
        self._rag = rag_service or RAGService(
            settings=self._settings, llm_factory=self._llm_factory
        )
        self._mcp_client = mcp_client

    def build_tools(
        self,
        *,
        user_id: str,
        tracker: ToolExecutionTracker,
    ) -> list[StructuredTool]:
        if self._mcp_client is not None:
            return self._mcp_client.build_langchain_tools(
                ["knowledge"], user_id=user_id, tracker=tracker
            )
        return create_knowledge_tools(
            self._rag, user_id=user_id, tracker=tracker
        )
