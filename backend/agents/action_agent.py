"""ActionAgent: specialist agent for tasks, email drafts, and approval-gated actions."""

from langchain_core.tools import StructuredTool

from backend.agents.base import BaseSpecialistAgent
from backend.connectors.service import ConnectorService
from backend.core.config import Settings
from backend.core.llm_factory import LLMFactory
from backend.middleware.pipeline import MiddlewarePipeline
from backend.schemas.agents import AgentResult, AgentRunRequest
from backend.services.mcp_client import ORBITMCPClient
from backend.tools.action_tools import ActionStore, create_action_tools
from backend.tools.base import ToolExecutionTracker
from backend.tools.utility_tools import create_utility_tools


class ActionAgent(BaseSpecialistAgent):
    """Specialist agent managing structured tasks, drafts, and human approval gates."""

    name = "action_agent"
    purpose = "Task creation/tracking, relative date resolution, email drafting, and approval gating."
    system_instructions = (
        "You are ORBIT's Action Agent. "
        "Use `resolve_relative_date` when dates like 'tomorrow' are mentioned, `create_task` / `list_tasks` / "
        "`update_task_status` for tasks, `draft_email` for local drafts, and any connected service tools "
        "(Gmail, Google Calendar, Google Drive, GitHub, Notion) when available in your tool list. "
        "NEVER claim an email, issue, page, or calendar event was sent/created without approval."
    )
    default_temperature = 0.1

    def __init__(
        self,
        *,
        action_store: ActionStore | None = None,
        connector_service: ConnectorService | None = None,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
        middleware: MiddlewarePipeline | None = None,
        mcp_client: ORBITMCPClient | None = None,
        approved_mcp_mutations: bool = False,
    ) -> None:
        super().__init__(settings=settings, llm_factory=llm_factory, middleware=middleware)
        self._action_store = action_store or ActionStore()
        self._connector_service = connector_service
        self._mcp_client = mcp_client
        self._approved_mcp_mutations = approved_mcp_mutations

    @property
    def action_store(self) -> ActionStore:
        return self._action_store

    def build_tools(
        self,
        *,
        user_id: str,
        tracker: ToolExecutionTracker,
    ) -> list[StructuredTool]:
        if self._mcp_client is not None:
            return [
                *self._mcp_client.build_langchain_tools(
                    ["task"],
                    user_id=user_id,
                    tracker=tracker,
                    approved_mutations=self._approved_mcp_mutations,
                ),
                *create_utility_tools(tracker=tracker),
            ]
        connector_tools = (
            self._connector_service.build_langchain_tools(
                user_id=user_id, tracker=tracker
            )
            if self._connector_service is not None
            else []
        )
        return [
            *create_action_tools(self._action_store, user_id=user_id, tracker=tracker),
            *connector_tools,
            *create_utility_tools(tracker=tracker),
        ]

    def postprocess_result(
        self,
        result: AgentResult,
        tracker: ToolExecutionTracker,
        request: AgentRunRequest,
    ) -> AgentResult:
        """Deterministically enforce requires_approval if external/email tools ran."""
        approval_tools = {
            "draft_email",
            "request_external_approval",
            "send_gmail_message",
            "create_calendar_event",
            "create_github_issue",
            "create_notion_page",
        }
        used_approval_tool = any(
            rec.tool_name in approval_tools and rec.status == "success"
            for rec in tracker.entries()
        )
        if used_approval_tool:
            return result.model_copy(
                update={
                    "requires_approval": True,
                    "status": "awaiting_approval",
                    "next_action": result.next_action
                    or "Human approval required before external execution.",
                }
            )
        return result
