"""ResearchAgent: specialist agent for live Tavily web search and source comparison."""

from langchain_core.tools import StructuredTool

from backend.agents.base import BaseSpecialistAgent
from backend.core.config import Settings
from backend.core.llm_factory import LLMFactory
from backend.middleware.pipeline import MiddlewarePipeline
from backend.services.mcp_client import ORBITMCPClient
from backend.tools.base import ToolExecutionTracker
from backend.tools.research_tools import create_research_tools
from backend.tools.utility_tools import create_utility_tools


class ResearchAgent(BaseSpecialistAgent):
    """Specialist agent performing multi-source web research, extraction, and comparisons."""

    name = "research_agent"
    purpose = "Live web search via Tavily, webpage extraction, pricing/math checks, and cited comparisons."
    system_instructions = (
        "You are ORBIT's Research Agent. "
        "Prefer `tavily_web_search` (`max_results=2` or `3`) to gather current sources; only call "
        "`fetch_webpage_text` if search snippets lack critical detail, and never retry blocked/403 URLs. "
        "Use `evaluate_math_expression` for exact numbers and cite observed source URLs concisely."
    )
    default_temperature = 0.2

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
        middleware: MiddlewarePipeline | None = None,
        mcp_client: ORBITMCPClient | None = None,
    ) -> None:
        super().__init__(settings=settings, llm_factory=llm_factory, middleware=middleware)
        self._mcp_client = mcp_client

    def build_tools(
        self,
        *,
        user_id: str,
        tracker: ToolExecutionTracker,
    ) -> list[StructuredTool]:
        if self._mcp_client is not None:
            return [
                *self._mcp_client.build_langchain_tools(
                    ["research"], user_id=user_id, tracker=tracker
                ),
                *create_utility_tools(tracker=tracker),
            ]
        return [
            *create_research_tools(settings=self._settings, tracker=tracker),
            *create_utility_tools(tracker=tracker),
        ]
