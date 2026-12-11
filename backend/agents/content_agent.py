"""ContentAgent: specialist agent for structured technical writing, quality review, and revision."""

from typing import TYPE_CHECKING

from langchain_core.tools import StructuredTool

from backend.agents.base import BaseSpecialistAgent
from backend.core.config import Settings
from backend.core.llm_factory import LLMFactory
from backend.middleware.pipeline import MiddlewarePipeline
from backend.prompts.templates import PromptRegistry
from backend.schemas.content import ArticleWorkflowRequest, ArticleWorkflowResponse
from backend.tools.base import ToolExecutionTracker
from backend.tools.content_tools import create_content_tools

if TYPE_CHECKING:
    from backend.graphs.content_graph import ArticleWritingWorkflow


class ContentAgent(BaseSpecialistAgent):
    """Specialist agent producing well-structured, reviewed, and revised technical content."""

    name = "content_agent"
    purpose = "Technical writing, structured reports, and autonomous review/revision workflows."
    system_instructions = (
        "You are ORBIT's Content Agent. "
        "Draft clear, structured markdown articles or reports with headings, then call "
        "`analyze_content_quality` on your draft to verify word count, headings, and structure before finalizing. "
        "Include your final polished article/report inside your response."
    )
    default_temperature = 0.4
    default_max_tokens = 2048

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
        middleware: MiddlewarePipeline | None = None,
        prompt_registry: PromptRegistry | None = None,
        article_workflow: "ArticleWritingWorkflow | None" = None,
    ) -> None:
        super().__init__(
            settings=settings, llm_factory=llm_factory, middleware=middleware
        )
        from backend.graphs.content_graph import ArticleWritingWorkflow

        self._article_workflow = article_workflow or ArticleWritingWorkflow(
            settings=self._settings,
            llm_factory=self._llm_factory,
            prompt_registry=prompt_registry or PromptRegistry(),
            middleware=self._middleware,
        )

    def build_tools(
        self,
        *,
        user_id: str,
        tracker: ToolExecutionTracker,
    ) -> list[StructuredTool]:
        return create_content_tools(tracker=tracker)

    def run_article_workflow(
        self, request: ArticleWorkflowRequest
    ) -> ArticleWorkflowResponse:
        """Execute the full Phase 9 Research -> Writer -> Reviewer -> Revision LangGraph."""
        return self._article_workflow.run(request)
