"""Pydantic-validated structured task planner powered by Groq structured outputs."""

from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from backend.core.config import Settings, get_settings
from backend.core.exceptions import ClassificationError
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.logging import get_logger
from backend.schemas.planning import (
    AgentName,
    ExtractedEntity,
    IntentResult,
    SentimentResult,
    StructuredTaskItem,
    TaskPlan,
)
from backend.tools.utility_tools import resolve_relative_date

logger = get_logger("task_planner")


class _PlannerLLMDraft(BaseModel):
    """Structured plan schema requested directly from the LLM."""

    objective: str = Field(..., min_length=1)
    subtasks: list[str] = Field(..., min_length=1)
    recommended_agents: list[AgentName] = Field(default_factory=list)
    entities: list[ExtractedEntity] = Field(default_factory=list)
    tasks: list[StructuredTaskItem] = Field(default_factory=list)
    requires_approval: bool = False


class StructuredTaskPlanner:
    """Transforms classified natural language into a validated TaskPlan."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)

    def build_plan(
        self,
        text: str,
        *,
        sentiment: SentimentResult,
        classification: IntentResult,
        reference_date: str | None = None,
        available_documents: list[str] | None = None,
    ) -> TaskPlan:
        """Generate and Pydantic-validate a structured TaskPlan."""
        cleaned = text.strip()
        if not cleaned:
            raise ClassificationError("Cannot build a task plan from empty input.")

        ref_date = reference_date or date.today().isoformat()
        lowered_input = cleaned.lower()
        task_or_date_cues = (
            "task",
            "remind",
            "todo",
            "to-do",
            "schedule",
            "tomorrow",
            "next week",
            "by friday",
            "by monday",
            "deadline",
            "due ",
            "email",
            "send ",
            "book ",
            "booking",
            "reserve",
            "calendar",
            "message ",
            "whatsapp",
        )
        has_task_cues = any(cue in lowered_input for cue in task_or_date_cues)
        intent_agent_map: dict[str, list[AgentName]] = {
            "knowledge_rag": ["knowledge_agent"],
            "web_research": ["research_agent"],
            "task_action": ["action_agent"],
            "content_creation": ["content_agent"],
        }

        # Zero-LLM fast path for straightforward non-task / non-multi_step intents
        if (
            classification.intent in {"chat", "memory_recall", "knowledge_rag", "web_research", "content_creation"}
            and not has_task_cues
        ):
            return TaskPlan(
                intent=classification.intent,
                sentiment=sentiment.sentiment,
                topic=classification.topic,
                objective=cleaned[:140],
                subtasks=[cleaned[:180]],
                recommended_agents=intent_agent_map.get(classification.intent, []),
                entities=[],
                tasks=[],
                requires_approval=False,
                confidence=classification.confidence,
            )

        model_name = (
            self._settings.orbit_planner_model or self._settings.orbit_default_model
        )
        fb_model = (
            self._settings.orbit_planner_fallback_model
            or self._settings.orbit_fallback_model
        )
        has_doc_ref = any(
            w in lowered_input for w in ("doc", "pdf", "file", "cv", "resume", "upload", "attach")
        )
        docs_hint = (
            f"Uploaded docs: {available_documents[:8]}. "
            "Use ONLY ['knowledge_agent'] for doc questions unless web search is explicitly requested.\n"
            if available_documents and (has_doc_ref or classification.intent != "task_action")
            else ""
        )

        system_prompt = (
            "You are ORBIT's Structured Task Planner.\n"
            f"Reference date today is: {ref_date} (YYYY-MM-DD).\n"
            f"Detected intent: {classification.intent} | Topic: {classification.topic} | "
            f"Sentiment: {sentiment.sentiment} (urgency={sentiment.urgency}).\n"
            f"{docs_hint}\n"
            "Extract a concrete, validated execution plan:\n"
            "1. objective: clear one-sentence goal.\n"
            "2. subtasks: ordered list of actionable steps.\n"
            "3. recommended_agents: choose from knowledge_agent, research_agent, action_agent, content_agent.\n"
            "4. entities: extract all named people, organizations, dates/relative days, products, technologies, documents, or targets.\n"
            "5. tasks: whenever the user asks for a reminder, task, follow-up, scheduling, or email/communication, "
            "you MUST populate at least one StructuredTaskItem with:\n"
            "   - task: concise task title (e.g., 'Follow up with hotel')\n"
            "   - priority: 'low', 'medium', or 'high'\n"
            "   - due_date: resolve relative dates like 'tomorrow' or 'next week' to YYYY-MM-DD using today's reference date\n"
            "   - actions: specific sub-actions (e.g., ['Create reminder', 'Draft quotation follow-up email'])\n"
            "   - requires_approval: true if the task involves emails, external communications, bookings, or calendar/external mutations.\n"
            "6. requires_approval: true if any task or action involves external communication (including preparing/sending emails), bookings, or external side effects."
        )

        try:
            draft, _, _ = self._llm_factory.invoke_structured_with_fallback(
                _PlannerLLMDraft,
                [SystemMessage(content=system_prompt), HumanMessage(content=cleaned)],
                config=LLMConfig(
                    model=model_name,
                    temperature=0.1,
                    max_tokens=512,
                    reasoning_effort="low",
                ),
                fallback_model=fb_model,
            )
        except Exception as exc:
            raise ClassificationError(
                f"StructuredTaskPlanner failed across primary/fallback models: {exc}"
            ) from exc

        # Deterministic safety guardrail: external communications/actions always require approval
        lowered_input = cleaned.lower()
        external_action_markers = (
            "email",
            "send ",
            "book ",
            "booking",
            "reserve",
            "calendar",
            "message ",
            "whatsapp",
        )
        needs_external_approval = any(m in lowered_input for m in external_action_markers)
        tasks = list(draft.tasks)
        if not tasks and (classification.intent == "task_action" or needs_external_approval):
            resolved_due: str | None = None
            for ent in draft.entities:
                if ent.entity_type == "date":
                    try:
                        resolved_due = resolve_relative_date(
                            ent.text, reference_date=ref_date
                        )["resolved_date"]
                        break
                    except Exception:
                        continue
            if resolved_due is None and "tomorrow" in lowered_input:
                resolved_due = resolve_relative_date(
                    "tomorrow", reference_date=ref_date
                )["resolved_date"]
            tasks = [
                StructuredTaskItem(
                    task=draft.objective,
                    priority="high" if sentiment.urgency == "high" else "medium",
                    due_date=resolved_due,
                    actions=list(draft.subtasks),
                    requires_approval=needs_external_approval,
                )
            ]

        if needs_external_approval:
            tasks = [
                t.model_copy(update={"requires_approval": True}) if not t.requires_approval else t
                for t in tasks
            ]

        requires_approval = (
            draft.requires_approval
            or needs_external_approval
            or any(t.requires_approval for t in tasks)
        )

        agents = list(draft.recommended_agents)
        if not agents:
            intent_agent_map = {
                "knowledge_rag": ["knowledge_agent"],
                "web_research": ["research_agent"],
                "task_action": ["action_agent"],
                "content_creation": ["content_agent"],
                "multi_step": ["research_agent", "action_agent"],
            }
            agents = intent_agent_map.get(classification.intent, [])
            if needs_external_approval and "action_agent" not in agents:
                agents.append("action_agent")

        return TaskPlan(
            intent=classification.intent,
            sentiment=sentiment.sentiment,
            topic=classification.topic,
            objective=draft.objective,
            subtasks=draft.subtasks,
            recommended_agents=agents,
            entities=draft.entities,
            tasks=tasks,
            requires_approval=requires_approval,
            confidence=classification.confidence,
        )
