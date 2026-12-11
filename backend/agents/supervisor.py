"""Dynamic LangGraph Supervisor Agent coordinating specialist ORBIT agents."""

from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, SystemMessage

from backend.core.config import Settings, get_settings
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.logging import get_logger
from backend.schemas.workflow import AgentDelegation, SupervisorDecision

if TYPE_CHECKING:
    from backend.graphs.state import OrbitSupervisorState

logger = get_logger("supervisor_agent")

_SUPERVISOR_SYSTEM_PROMPT = (
    "You are ORBIT's Supervisor Agent orchestrating four specialist agents:\n"
    "- knowledge_agent: searches and answers from uploaded PDFs/documents via RAG. IMPORTANT: When the user attached a document or asks about their uploaded files without explicitly asking for online web search, delegate ONLY to knowledge_agent (do NOT delegate to research_agent).\n"
    "- research_agent: searches the live web via Tavily, extracts pages, compares sources.\n"
    "- action_agent: creates/lists/updates tasks and reminders, resolves dates, and prepares approval-gated email drafts. ALWAYS choose action_agent (NEVER content_agent) when tasks, reminders, or emails are requested.\n"
    "- content_agent: writes and quality-checks structured articles, blog posts, and technical reports (NOT emails or tasks).\n\n"
    "Inspect the TaskPlan, already-completed agent_results, and errors, then choose the next action:\n"
    "1. action='delegate': issue 1 delegation for sequential execution (e.g., research first, then action/content using findings), "
    "or 2+ delegations simultaneously when independent (e.g., knowledge_agent + research_agent in parallel). "
    "Do NOT re-delegate an agent that already completed successfully.\n"
    "2. action='request_approval': if an agent produced an item awaiting approval and no approval decision exists yet.\n"
    "3. action='validate_and_finish': if all required subtasks are complete or the request is simple chat/memory recall needing no specialist tools.\n"
    "4. action='recover_from_error': if critical agents failed and remaining attempts cannot complete the request."
)


class SupervisorAgent:
    """Makes dynamic, state-driven routing and delegation decisions for ORBIT."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)

    def decide(self, state: "OrbitSupervisorState") -> SupervisorDecision:
        """Compute the next orchestration action from shared workflow state."""
        step_count = int(state.get("step_count", 0))
        max_steps = int(state.get("max_steps", 6))
        results: list[dict[str, Any]] = list(state.get("agent_results", []))
        errors: list[str] = list(state.get("errors", []))
        task_plan: dict[str, Any] = dict(state.get("task_plan", {}))
        approval_resolution = state.get("approval_resolution")

        # Guardrail 1: Enforce max execution step limit
        if step_count >= max_steps:
            logger.warning(
                "Supervisor reached max_steps (%d/%d); forcing validate_and_finish",
                step_count,
                max_steps,
            )
            return SupervisorDecision(
                action="validate_and_finish",
                delegations=[],
                reasoning=f"Reached execution limit ({step_count}/{max_steps} steps).",
            )

        # Guardrail 2: Pending human approval always triggers approval checkpoint before finishing
        pending_approval = any(
            r.get("requires_approval") and r.get("status") == "awaiting_approval"
            for r in results
        )
        if pending_approval and approval_resolution is None:
            return SupervisorDecision(
                action="request_approval",
                delegations=[],
                reasoning="Specialist agent queued an external action requiring human approval.",
            )

        completed_agents = {
            r.get("agent_name")
            for r in results
            if r.get("status") in {"completed", "awaiting_approval"}
        }
        failed_agents = {
            r.get("agent_name") for r in results if r.get("status") == "failed"
        }
        attempted_agents = completed_agents | failed_agents

        # Guardrail 3: Fast finish for simple chat or memory recall with no tool-using agent recommended
        intent = task_plan.get("intent", "chat")
        recommended = [r for r in task_plan.get("recommended_agents", []) if r not in attempted_agents]
        if intent in {"chat", "memory_recall"} and not recommended and not results:
            return SupervisorDecision(
                action="validate_and_finish",
                delegations=[],
                reasoning=f"Intent '{intent}' is conversational/memory recall needing no external specialist.",
            )

        # Latency optimization: single-agent non-multi_step intents delegate & finish without extra LLM hops
        if not results and intent != "multi_step" and len(recommended) == 1:
            return SupervisorDecision(
                action="delegate",
                delegations=[
                    AgentDelegation(
                        agent_name=recommended[0],  # type: ignore[arg-type]
                        subtask_instruction=state["user_input"],
                    )
                ],
                reasoning=f"Direct single-specialist delegation for intent '{intent}'.",
            )

        if results and intent != "multi_step" and not recommended:
            if completed_agents:
                return SupervisorDecision(
                    action="validate_and_finish",
                    delegations=[],
                    reasoning="Single-specialist execution finished cleanly.",
                )
            return SupervisorDecision(
                action="recover_from_error",
                delegations=[],
                reasoning="Delegated specialist failed; moving to error recovery.",
            )

        # Build concise state digest for the Supervisor LLM
        results_digest = [
            {
                "agent_name": r.get("agent_name"),
                "status": r.get("status"),
                "summary": str(r.get("summary", ""))[:400],
                "findings_count": len(r.get("findings", [])),
                "requires_approval": r.get("requires_approval", False),
            }
            for r in results
        ]

        compact_plan = {
            "intent": task_plan.get("intent"),
            "objective": str(task_plan.get("objective", ""))[:180],
            "recommended_agents": task_plan.get("recommended_agents", []),
            "subtasks": [str(s)[:120] for s in (task_plan.get("subtasks") or [])[:5]],
        }
        prompt_payload = (
            f"User request: {state['user_input'][:400]}\n"
            f"Step: {step_count + 1} of {max_steps}\n"
            f"TaskPlan: {compact_plan}\n"
            f"Completed: {sorted(completed_agents)} | Failed: {sorted(failed_agents)}\n"
            f"Results: {results_digest}\n"
            f"Errors: {errors[:3]}\n"
        )

        try:
            decision, _, _ = self._llm_factory.invoke_structured_with_fallback(
                SupervisorDecision,
                [
                    SystemMessage(content=_SUPERVISOR_SYSTEM_PROMPT),
                    HumanMessage(content=prompt_payload),
                ],
                config=LLMConfig(
                    model=self._settings.orbit_planner_model or self._settings.orbit_default_model,
                    temperature=0.0,
                    max_tokens=384,
                    reasoning_effort="low",
                ),
                fallback_model=self._settings.orbit_fallback_model,
            )
        except Exception as exc:
            logger.warning("Supervisor LLM decision failed (%s); using deterministic fallback", exc)
            return self._deterministic_fallback(
                state=state,
                completed_agents=completed_agents,
                failed_agents=failed_agents,
                recommended=recommended,
            )

        # Sanitize delegations: never re-run an already completed OR failed agent in the same turn
        if decision.action == "delegate":
            filtered = [
                d for d in decision.delegations if d.agent_name not in attempted_agents
            ]
            if not filtered:
                if errors and not completed_agents:
                    return SupervisorDecision(
                        action="recover_from_error",
                        delegations=[],
                        reasoning="All attempted agents failed; moving to error recovery.",
                    )
                return SupervisorDecision(
                    action="validate_and_finish",
                    delegations=[],
                    reasoning="All delegated specialists already completed.",
                )
            return decision.model_copy(update={"delegations": filtered})

        return decision

    @staticmethod
    def _deterministic_fallback(
        *,
        state: "OrbitSupervisorState",
        completed_agents: set[Any],
        failed_agents: set[Any],
        recommended: list[str],
    ) -> SupervisorDecision:
        remaining = [
            a
            for a in recommended
            if a in {"knowledge_agent", "research_agent", "action_agent", "content_agent"}
            and a not in completed_agents
            and a not in failed_agents
        ]
        if remaining:
            return SupervisorDecision(
                action="delegate",
                delegations=[
                    AgentDelegation(
                        agent_name=remaining[0],  # type: ignore[arg-type]
                        subtask_instruction=state["user_input"],
                    )
                ],
                reasoning=f"Deterministic fallback delegation to remaining agent '{remaining[0]}'.",
            )
        if failed_agents and not completed_agents:
            return SupervisorDecision(
                action="recover_from_error",
                delegations=[],
                reasoning="All specialist agents failed; entering error recovery.",
            )
        return SupervisorDecision(
            action="validate_and_finish",
            delegations=[],
            reasoning="Fallback completion.",
        )
