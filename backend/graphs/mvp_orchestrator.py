"""LangGraph MVP Orchestrator coordinating classification, pipelines, and state memory."""

from datetime import date
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from backend.classifiers.intent import IntentAndTopicClassifier
from backend.classifiers.sentiment import SentimentClassifier
from backend.classifiers.task_planner import StructuredTaskPlanner
from backend.core.config import Settings, get_settings
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.logging import get_logger
from backend.graphs.mvp_state import OrbitMVPState
from backend.memory.state_memory import UniversalStateMemory, UserMemoryProfile
from backend.rag.retrieval import RAGService
from backend.schemas.orchestrator import (
    OrbitRunRequest,
    OrbitRunResponse,
    OrbitThreadStateResponse,
    PipelineStepResult,
)
from backend.schemas.planning import (
    IntentResult,
    SentimentResult,
    StructuredTaskItem,
    TaskPlan,
)
from backend.schemas.rag import RAGQueryRequest

logger = get_logger("mvp_orchestrator")


class _ConversationalStructuredOutput(BaseModel):
    answer: str = Field(..., min_length=1)
    key_points: list[str] = Field(default_factory=list)
    used_memory: bool = False


class _ResearchStructuredOutput(BaseModel):
    summary: str = Field(..., min_length=1)
    research_questions: list[str] = Field(default_factory=list)
    comparison_criteria: list[str] = Field(default_factory=list)
    preliminary_findings: list[str] = Field(default_factory=list)
    verification_needed: list[str] = Field(default_factory=list)


class _ActionStructuredOutput(BaseModel):
    summary: str = Field(..., min_length=1)
    structured_tasks: list[StructuredTaskItem] = Field(default_factory=list)
    email_subject: str | None = None
    email_draft: str | None = None
    approval_reason: str | None = None


class _ContentStructuredOutput(BaseModel):
    title: str = Field(..., min_length=1)
    outline: list[str] = Field(default_factory=list)
    draft: str = Field(..., min_length=1)
    review_score: int = Field(..., ge=1, le=10)
    review_feedback: str = Field(..., min_length=1)


class OrbitMVPOrchestrator:
    """Unified LangGraph workflow orchestrator with state memory and resilient routing."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
        state_memory: UniversalStateMemory | None = None,
        sentiment_classifier: SentimentClassifier | None = None,
        intent_classifier: IntentAndTopicClassifier | None = None,
        task_planner: StructuredTaskPlanner | None = None,
        rag_service: RAGService | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._memory = state_memory or UniversalStateMemory(
            llm_factory=self._llm_factory,
            settings=self._settings,
        )
        self._sentiment = sentiment_classifier or SentimentClassifier(
            self._settings, self._llm_factory
        )
        self._intent = intent_classifier or IntentAndTopicClassifier(
            self._settings, self._llm_factory
        )
        self._planner = task_planner or StructuredTaskPlanner(
            self._settings, self._llm_factory
        )
        self._rag = rag_service or RAGService(
            settings=self._settings,
            llm_factory=self._llm_factory,
        )
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(OrbitMVPState)

        builder.add_node("load_memory", self._load_memory_node)
        builder.add_node("analyze_and_plan", self._analyze_and_plan_node)
        builder.add_node("conversational_pipeline", self._conversational_pipeline_node)
        builder.add_node("knowledge_pipeline", self._knowledge_pipeline_node)
        builder.add_node("research_pipeline", self._research_pipeline_node)
        builder.add_node("action_pipeline", self._action_pipeline_node)
        builder.add_node("content_pipeline", self._content_pipeline_node)
        builder.add_node("aggregate_and_respond", self._aggregate_node)
        builder.add_node("persist_memory", self._persist_memory_node)

        builder.add_edge(START, "load_memory")
        builder.add_edge("load_memory", "analyze_and_plan")
        builder.add_conditional_edges(
            "analyze_and_plan",
            self._route_by_plan,
            {
                "conversational": "conversational_pipeline",
                "knowledge": "knowledge_pipeline",
                "research": "research_pipeline",
                "action": "action_pipeline",
                "content": "content_pipeline",
            },
        )
        builder.add_edge("conversational_pipeline", "aggregate_and_respond")
        builder.add_edge("knowledge_pipeline", "aggregate_and_respond")
        builder.add_edge("research_pipeline", "aggregate_and_respond")
        builder.add_edge("action_pipeline", "aggregate_and_respond")
        builder.add_edge("content_pipeline", "aggregate_and_respond")
        builder.add_edge("aggregate_and_respond", "persist_memory")
        builder.add_edge("persist_memory", END)

        return builder.compile(
            checkpointer=self._memory.checkpointer,
            store=self._memory.store,
        )

    def _load_memory_node(self, state: OrbitMVPState) -> dict[str, Any]:
        memory_ctx = self._memory.format_memory_context(
            state["user_id"], query=state.get("user_input")
        )
        trace = [*state.get("pipeline_trace", []), "load_memory"]
        return {
            "memory_context": memory_ctx,
            "pipeline_trace": trace,
            "pipeline_outputs": [],
        }

    def _analyze_and_plan_node(self, state: OrbitMVPState) -> dict[str, Any]:
        text = state["user_input"]
        ref_date = state["reference_date"]
        sentiment_res = self._sentiment.classify(text)
        intent_res = self._intent.classify(text)
        plan = self._planner.build_plan(
            text,
            sentiment=sentiment_res,
            classification=intent_res,
            reference_date=ref_date,
        )
        route = self._select_route(plan)
        trace = [*state.get("pipeline_trace", []), f"analyze_and_plan->{route}"]
        return {
            "sentiment": sentiment_res.model_dump(mode="json"),
            "classification": intent_res.model_dump(mode="json"),
            "task_plan": plan.model_dump(mode="json"),
            "active_route": route,
            "requires_approval": plan.requires_approval,
            "pipeline_trace": trace,
        }

    @staticmethod
    def _select_route(plan: TaskPlan) -> Literal["conversational", "knowledge", "research", "action", "content"]:
        if plan.intent == "task_action" or plan.tasks or plan.requires_approval:
            return "action"
        if plan.intent == "memory_recall":
            return "conversational"
        if plan.intent == "knowledge_rag":
            return "knowledge"
        if plan.intent == "content_creation":
            return "content"
        if plan.intent in {"web_research", "multi_step"}:
            return "research"
        if plan.intent == "chat":
            return "conversational"
        if "knowledge_agent" in plan.recommended_agents:
            return "knowledge"
        if "content_agent" in plan.recommended_agents:
            return "content"
        if "research_agent" in plan.recommended_agents:
            return "research"
        return "conversational"

    @staticmethod
    def _route_by_plan(state: OrbitMVPState) -> str:
        return state["active_route"]

    def _conversational_pipeline_node(self, state: OrbitMVPState) -> dict[str, Any]:
        recent_turns = state.get("messages", [])[-10:]
        mem = state.get("memory_context", {})
        sys_msg = SystemMessage(
            content=(
                "You are ORBIT, an intelligent personal AI assistant. "
                "Use the provided conversation history and universal user state memory when relevant. "
                "Never fabricate facts.\n"
                f"Universal user memory: {mem}"
            )
        )
        out, model_used, fb_used = self._llm_factory.invoke_structured_with_fallback(
            _ConversationalStructuredOutput,
            [sys_msg, *recent_turns],
            config=LLMConfig(
                model=self._settings.orbit_default_model,
                temperature=0.3,
                max_tokens=1024,
            ),
            fallback_model=self._settings.orbit_fallback_model,
        )
        step = PipelineStepResult(
            pipeline_name="conversational_pipeline",
            status="completed",
            summary=out.answer,
            structured_data=out.model_dump(mode="json"),
            model_used=model_used,
            fallback_used=fb_used,
        )
        return {
            "pipeline_outputs": [*state.get("pipeline_outputs", []), step.model_dump(mode="json")],
            "pipeline_trace": [*state.get("pipeline_trace", []), "conversational_pipeline"],
            "model_used": model_used,
            "fallback_used": fb_used,
        }

    def _knowledge_pipeline_node(self, state: OrbitMVPState) -> dict[str, Any]:
        rag_res = self._rag.answer_question(
            RAGQueryRequest(
                user_id=state["user_id"],
                query=state["user_input"],
            )
        )
        step = PipelineStepResult(
            pipeline_name="knowledge_pipeline",
            status="completed",
            summary=rag_res.answer,
            structured_data=rag_res.model_dump(mode="json"),
            model_used=rag_res.model_used,
            fallback_used=rag_res.fallback_used,
        )
        return {
            "pipeline_outputs": [*state.get("pipeline_outputs", []), step.model_dump(mode="json")],
            "pipeline_trace": [*state.get("pipeline_trace", []), "knowledge_pipeline"],
            "model_used": rag_res.model_used,
            "fallback_used": rag_res.fallback_used,
        }

    def _research_pipeline_node(self, state: OrbitMVPState) -> dict[str, Any]:
        plan = state["task_plan"]
        sys_msg = SystemMessage(
            content=(
                "You are ORBIT's Research Pipeline. "
                "Given the user's research objective and plan, structure key research questions, "
                "comparison criteria, grounded conceptual analysis, and clearly list what requires live web verification.\n"
                f"TaskPlan: {plan}\nUser memory: {state.get('memory_context', {})}"
            )
        )
        out, model_used, fb_used = self._llm_factory.invoke_structured_with_fallback(
            _ResearchStructuredOutput,
            [sys_msg, HumanMessage(content=state["user_input"])],
            config=LLMConfig(
                model=self._settings.orbit_default_model,
                temperature=0.2,
                max_tokens=1536,
            ),
            fallback_model=self._settings.orbit_fallback_model,
        )
        step = PipelineStepResult(
            pipeline_name="research_pipeline",
            status="completed",
            summary=out.summary,
            structured_data=out.model_dump(mode="json"),
            model_used=model_used,
            fallback_used=fb_used,
        )
        return {
            "pipeline_outputs": [*state.get("pipeline_outputs", []), step.model_dump(mode="json")],
            "pipeline_trace": [*state.get("pipeline_trace", []), "research_pipeline"],
            "model_used": model_used,
            "fallback_used": fb_used,
        }

    def _action_pipeline_node(self, state: OrbitMVPState) -> dict[str, Any]:
        plan = state["task_plan"]
        sys_msg = SystemMessage(
            content=(
                "You are ORBIT's Action Pipeline. "
                "Produce validated structured tasks and any requested email/message draft. "
                "Do NOT claim external emails or bookings were already sent.\n"
                f"Reference date: {state['reference_date']}\n"
                f"TaskPlan: {plan}"
            )
        )
        out, model_used, fb_used = self._llm_factory.invoke_structured_with_fallback(
            _ActionStructuredOutput,
            [sys_msg, HumanMessage(content=state["user_input"])],
            config=LLMConfig(
                model=self._settings.orbit_default_model,
                temperature=0.1,
                max_tokens=1024,
            ),
            fallback_model=self._settings.orbit_fallback_model,
        )
        needs_approval = state.get("requires_approval", False) or any(
            t.requires_approval for t in out.structured_tasks
        ) or bool(out.email_draft)

        step = PipelineStepResult(
            pipeline_name="action_pipeline",
            status="awaiting_approval" if needs_approval else "completed",
            summary=out.summary,
            structured_data=out.model_dump(mode="json"),
            model_used=model_used,
            fallback_used=fb_used,
        )
        return {
            "requires_approval": needs_approval,
            "pipeline_outputs": [*state.get("pipeline_outputs", []), step.model_dump(mode="json")],
            "pipeline_trace": [*state.get("pipeline_trace", []), "action_pipeline"],
            "model_used": model_used,
            "fallback_used": fb_used,
        }

    def _content_pipeline_node(self, state: OrbitMVPState) -> dict[str, Any]:
        plan = state["task_plan"]
        sys_msg = SystemMessage(
            content=(
                "You are ORBIT's Content Pipeline. "
                "Generate a structured outline, clear technical draft, and an honest self-review score (1-10) with feedback.\n"
                f"TaskPlan: {plan}\nUser memory: {state.get('memory_context', {})}"
            )
        )
        out, model_used, fb_used = self._llm_factory.invoke_structured_with_fallback(
            _ContentStructuredOutput,
            [sys_msg, HumanMessage(content=state["user_input"])],
            config=LLMConfig(
                model=self._settings.orbit_default_model,
                temperature=0.4,
                max_tokens=1536,
            ),
            fallback_model=self._settings.orbit_fallback_model,
        )
        step = PipelineStepResult(
            pipeline_name="content_pipeline",
            status="completed",
            summary=f"{out.title} (Review score: {out.review_score}/10)",
            structured_data=out.model_dump(mode="json"),
            model_used=model_used,
            fallback_used=fb_used,
        )
        return {
            "pipeline_outputs": [*state.get("pipeline_outputs", []), step.model_dump(mode="json")],
            "pipeline_trace": [*state.get("pipeline_trace", []), "content_pipeline"],
            "model_used": model_used,
            "fallback_used": fb_used,
        }

    def _aggregate_node(self, state: OrbitMVPState) -> dict[str, Any]:
        outputs = state.get("pipeline_outputs", [])
        if not outputs:
            response_text = "No pipeline output was produced."
        else:
            primary = outputs[-1]
            data = primary.get("structured_data", {})
            if primary["pipeline_name"] == "conversational_pipeline":
                response_text = data.get("answer", primary["summary"])
            elif primary["pipeline_name"] == "content_pipeline":
                response_text = (
                    f"# {data.get('title', 'Draft')}\n\n"
                    f"{data.get('draft', primary['summary'])}\n\n"
                    f"**Self-Review ({data.get('review_score', '?')}/10):** {data.get('review_feedback', '')}"
                )
            elif primary["pipeline_name"] == "action_pipeline":
                approval_note = (
                    "\n\n[Approval Required] Review the prepared tasks/draft before external execution."
                    if state.get("requires_approval")
                    else ""
                )
                draft_part = (
                    f"\n\nSubject: {data.get('email_subject', '')}\n{data.get('email_draft', '')}"
                    if data.get("email_draft")
                    else ""
                )
                response_text = f"{primary['summary']}{draft_part}{approval_note}"
            elif primary["pipeline_name"] == "knowledge_pipeline":
                cites = data.get("citations", [])
                if cites:
                    cite_lines = ", ".join(
                        f"[Source {c['source_index']}: {c['filename']} p.{c['page']}]"
                        for c in cites
                    )
                    response_text = f"{primary['summary']}\n\nSources: {cite_lines}"
                else:
                    response_text = primary["summary"]
            else:
                response_text = primary["summary"]

        return {
            "final_response": response_text,
            "messages": [AIMessage(content=response_text)],
            "pipeline_trace": [*state.get("pipeline_trace", []), "aggregate_and_respond"],
        }

    def _persist_memory_node(self, state: OrbitMVPState) -> dict[str, Any]:
        objective = state.get("task_plan", {}).get("objective", "")
        updated = self._memory.extract_and_update(
            user_id=state["user_id"],
            user_input=state["user_input"],
            objective=objective,
            assistant_reply=state.get("final_response", ""),
            session_id=state.get("session_id"),
        )
        self._memory.threads.upsert_thread(
            user_id=state["user_id"],
            session_id=state["session_id"],
            message_count=len(state.get("messages", [])),
            activate=True,
        )
        return {
            "memory_context": updated.model_dump(mode="json"),
            "pipeline_trace": [*state.get("pipeline_trace", []), "persist_memory"],
        }

    def run(self, request: OrbitRunRequest) -> OrbitRunResponse:
        """Execute the full ORBIT MVP LangGraph pipeline with checkpointed state."""
        ref_date = request.reference_date or date.today().isoformat()
        thread_id = self._memory.build_thread_id(request.user_id, request.session_id)
        config = {"configurable": {"thread_id": thread_id}}

        initial_state: OrbitMVPState = {
            "messages": [HumanMessage(content=request.message)],
            "user_id": request.user_id,
            "session_id": request.session_id,
            "thread_id": thread_id,
            "user_input": request.message,
            "reference_date": ref_date,
            "memory_context": {},
            "sentiment": {},
            "classification": {},
            "task_plan": {},
            "active_route": "conversational",
            "pipeline_outputs": [],
            "pipeline_trace": [],
            "requires_approval": False,
            "final_response": "",
            "model_used": self._settings.orbit_default_model,
            "fallback_used": False,
        }

        final_state = self._graph.invoke(initial_state, config=config)

        return OrbitRunResponse(
            user_id=request.user_id,
            session_id=request.session_id,
            thread_id=thread_id,
            active_route=final_state["active_route"],
            pipeline_trace=final_state["pipeline_trace"],
            sentiment=SentimentResult(**final_state["sentiment"]),
            classification=IntentResult(**final_state["classification"]),
            task_plan=TaskPlan(**final_state["task_plan"]),
            pipeline_outputs=[
                PipelineStepResult(**item) for item in final_state["pipeline_outputs"]
            ],
            requires_approval=final_state["requires_approval"],
            final_response=final_state["final_response"],
            model_used=final_state["model_used"],
            fallback_used=final_state["fallback_used"],
            memory_snapshot=UserMemoryProfile(**final_state["memory_context"]),
        )

    def get_thread_state(self, user_id: str, session_id: str) -> OrbitThreadStateResponse:
        """Inspect persisted LangGraph checkpoint state for a user:session thread."""
        thread_id = self._memory.build_thread_id(user_id, session_id)
        snapshot = self._graph.get_state({"configurable": {"thread_id": thread_id}})
        values = snapshot.values or {}
        return OrbitThreadStateResponse(
            user_id=user_id,
            session_id=session_id,
            thread_id=thread_id,
            message_count=len(values.get("messages", [])),
            active_route=values.get("active_route"),
            pipeline_trace=values.get("pipeline_trace", []),
            last_task_plan=values.get("task_plan") or None,
            last_final_response=values.get("final_response") or None,
        )

    def get_user_memory(self, user_id: str) -> UserMemoryProfile:
        """Inspect universal cross-thread memory stored for a user."""
        return self._memory.get_profile(user_id)
