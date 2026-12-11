"""Main LangGraph Multi-Agent Orchestrator with sequential/parallel Send and approval interrupts."""

import re
import time
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from backend.agents.action_agent import ActionAgent
from backend.agents.base import BaseSpecialistAgent
from backend.agents.content_agent import ContentAgent
from backend.agents.knowledge_agent import KnowledgeAgent
from backend.agents.research_agent import ResearchAgent
from backend.agents.supervisor import SupervisorAgent
from backend.classifiers.intent import IntentAndTopicClassifier
from backend.classifiers.sentiment import SentimentClassifier
from backend.classifiers.task_planner import StructuredTaskPlanner
from backend.connectors import ConnectorService
from backend.core.config import Settings, get_settings
from backend.core.exceptions import RequestValidationError
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.logging import get_logger
from backend.core.model_router import select_model_for_effort
from backend.graphs.state import OrbitSupervisorState
from backend.memory.state_memory import UniversalStateMemory, UserMemoryProfile
from backend.middleware.pipeline import MiddlewarePipeline
from backend.rag.retrieval import RAGService
from backend.schemas.agents import AgentResult, AgentRunRequest
from backend.schemas.planning import IntentResult, SentimentResult, TaskPlan
from backend.schemas.workflow import (
    WorkflowResumeRequest,
    WorkflowRunRequest,
    WorkflowRunResponse,
    WorkflowStateResponse,
)
from backend.tools.action_tools import ActionStore

logger = get_logger("main_graph")


class OrbitMultiAgentWorkflow:
    """Coordinates Supervisor, Specialist Agents, Parallel Dispatch, and Approval Gates."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
        state_memory: UniversalStateMemory | None = None,
        rag_service: RAGService | None = None,
        action_store: ActionStore | None = None,
        connector_service: ConnectorService | None = None,
        middleware: MiddlewarePipeline | None = None,
        supervisor: SupervisorAgent | None = None,
        knowledge_agent: KnowledgeAgent | None = None,
        research_agent: ResearchAgent | None = None,
        action_agent: ActionAgent | None = None,
        content_agent: ContentAgent | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._middleware = middleware or MiddlewarePipeline(
            settings=self._settings, llm_factory=self._llm_factory
        )
        self._memory = state_memory or UniversalStateMemory(
            llm_factory=self._llm_factory,
            settings=self._settings,
        )
        self._rag = rag_service or RAGService(
            settings=self._settings,
            llm_factory=self._llm_factory,
        )
        self._action_store = action_store or ActionStore()
        self._connectors = connector_service

        self._sentiment = SentimentClassifier(self._settings, self._llm_factory)
        self._intent = IntentAndTopicClassifier(self._settings, self._llm_factory)
        self._planner = StructuredTaskPlanner(self._settings, self._llm_factory)

        self._supervisor = supervisor or SupervisorAgent(
            settings=self._settings,
            llm_factory=self._llm_factory,
        )
        self._agents: dict[str, BaseSpecialistAgent] = {
            "knowledge_agent": knowledge_agent
            or KnowledgeAgent(
                rag_service=self._rag,
                settings=self._settings,
                llm_factory=self._llm_factory,
                middleware=self._middleware,
            ),
            "research_agent": research_agent
            or ResearchAgent(
                settings=self._settings,
                llm_factory=self._llm_factory,
                middleware=self._middleware,
            ),
            "action_agent": action_agent
            or ActionAgent(
                action_store=self._action_store,
                connector_service=self._connectors,
                settings=self._settings,
                llm_factory=self._llm_factory,
                middleware=self._middleware,
            ),
            "content_agent": content_agent
            or ContentAgent(
                settings=self._settings,
                llm_factory=self._llm_factory,
                middleware=self._middleware,
            ),
        }

        self._graph = self._build_graph()

    @property
    def action_store(self) -> ActionStore:
        return self._action_store

    def _build_graph(self):
        builder = StateGraph(OrbitSupervisorState)

        builder.add_node("load_memory", self._load_memory_node)
        builder.add_node("classify_and_plan", self._classify_and_plan_node)
        builder.add_node("supervisor", self._supervisor_node)
        builder.add_node("knowledge_agent", self._make_agent_node("knowledge_agent"))
        builder.add_node("research_agent", self._make_agent_node("research_agent"))
        builder.add_node("action_agent", self._make_agent_node("action_agent"))
        builder.add_node("content_agent", self._make_agent_node("content_agent"))
        builder.add_node("approval_checkpoint", self._approval_checkpoint_node)
        builder.add_node("error_recovery", self._error_recovery_node)
        builder.add_node("result_validation", self._result_validation_node)
        builder.add_node("persist_memory", self._persist_memory_node)

        builder.add_edge(START, "load_memory")
        builder.add_edge("load_memory", "classify_and_plan")
        builder.add_edge("classify_and_plan", "supervisor")

        builder.add_conditional_edges(
            "supervisor",
            self._route_from_supervisor,
            [
                "knowledge_agent",
                "research_agent",
                "action_agent",
                "content_agent",
                "approval_checkpoint",
                "error_recovery",
                "result_validation",
            ],
        )

        for agent_node in (
            "knowledge_agent",
            "research_agent",
            "action_agent",
            "content_agent",
        ):
            builder.add_edge(agent_node, "supervisor")

        builder.add_edge("approval_checkpoint", "result_validation")
        builder.add_edge("error_recovery", "result_validation")
        builder.add_edge("result_validation", "persist_memory")
        builder.add_edge("persist_memory", END)

        return builder.compile(
            checkpointer=self._memory.checkpointer,
            store=self._memory.store,
        )

    def _load_memory_node(self, state: OrbitSupervisorState) -> dict[str, Any]:
        mem = self._memory.format_memory_context(
            state["user_id"], query=state.get("user_input")
        )
        return {
            "memory_context": mem,
            "trace": ["load_memory"],
        }

    def _classify_and_plan_node(self, state: OrbitSupervisorState) -> dict[str, Any]:
        text = state["user_input"]
        ref_date = state["reference_date"]
        user_docs = [d.filename for d in self._rag.list_documents(state["user_id"])]
        sentiment_res = self._sentiment.classify(text)
        intent_res = self._intent.classify(text)

        low_text = text.lower()
        explicit_web = any(
            kw in low_text
            for kw in ("search online", "search the web", "on the internet", "browse web")
        )
        personal_doc_cues = (
            "[user attached document",
            "my cv",
            "the cv",
            "resume",
            "attached",
            "uploaded",
            "my file",
            "the file",
            "this file",
            "my document",
            "the document",
            "this document",
            "this doc",
            "my pdf",
            "the pdf",
            "this pdf",
            "in this",
            "in it",
            "from this",
            "about this",
            "portfolio",
            "drive details",
        )
        mentions_uploaded_name = any(
            stem in low_text
            for fname in user_docs
            for stem in (fname.lower(), fname.rsplit(".", 1)[0].lower())
            if len(stem) >= 2
        )
        # Route document/CV questions (and follow-ups like "i already attached the CV") straight to KnowledgeAgent
        if user_docs and not explicit_web and (
            any(cue in low_text for cue in personal_doc_cues) or mentions_uploaded_name
        ):
            intent_res = intent_res.model_copy(update={"intent": "knowledge_rag"})

        connector_cues = (
            "gmail",
            "inbox",
            "unread email",
            "my emails",
            "google calendar",
            "calendar event",
            "my schedule",
            "google drive",
            "github",
            "repository",
            "repo ",
            "pull request",
            "notion",
        )
        enabled_connectors = (
            self._connectors.get_enabled_connector_names(state["user_id"])
            if self._connectors is not None
            else []
        )
        if enabled_connectors and any(cue in low_text for cue in connector_cues):
            if intent_res.intent in {"chat", "memory_recall", "knowledge_rag"} and not mentions_uploaded_name:
                intent_res = intent_res.model_copy(update={"intent": "task_action"})

        plan = self._planner.build_plan(
            text,
            sentiment=sentiment_res,
            classification=intent_res,
            reference_date=ref_date,
            available_documents=user_docs,
        )
        effort_profile = select_model_for_effort(
            state.get("reasoning_effort", "auto"),
            prompt=text,
            intent=plan.intent,
            settings=self._settings,
        )
        # Ensure chat/memory recall stays fast without calling LLM planner needlessly unless tasks exist
        return {
            "sentiment": sentiment_res.model_dump(mode="json"),
            "classification": intent_res.model_dump(mode="json"),
            "task_plan": plan.model_dump(mode="json"),
            "selected_model": effort_profile.model,
            "selected_max_tokens": effort_profile.max_tokens,
            "selected_max_iterations": effort_profile.max_iterations,
            "selected_read_max_chars": effort_profile.read_max_chars,
            "trace": [f"classify_and_plan({plan.intent})"],
        }

    def _supervisor_node(self, state: OrbitSupervisorState) -> dict[str, Any]:
        decision = self._supervisor.decide(state)
        next_step = int(state.get("step_count", 0)) + 1

        approval_payload = state.get("approval_payload")
        if decision.action == "request_approval":
            awaiting = [
                r
                for r in state.get("agent_results", [])
                if r.get("requires_approval")
            ]
            approval_payload = {
                "reason": decision.reasoning,
                "items": [
                    {
                        "agent_name": r.get("agent_name"),
                        "summary": r.get("summary"),
                        "next_action": r.get("next_action"),
                    }
                    for r in awaiting
                ],
                "user_id": state["user_id"],
                "session_id": state["session_id"],
            }

        delegation_dicts = [d.model_dump(mode="json") for d in decision.delegations]
        trace_tag = (
            f"supervisor->{decision.action}({[d['agent_name'] for d in delegation_dicts]})"
            if delegation_dicts
            else f"supervisor->{decision.action}"
        )

        return {
            "step_count": next_step,
            "supervisor_action": decision.action,
            "pending_delegations": delegation_dicts,
            "approval_payload": approval_payload,
            "trace": [trace_tag],
        }

    @staticmethod
    def _route_from_supervisor(state: OrbitSupervisorState) -> Any:
        action = state.get("supervisor_action", "validate_and_finish")
        delegations = state.get("pending_delegations", [])

        if action == "delegate" and delegations:
            # Supports both single-agent sequential dispatch and multi-agent parallel Send fan-out
            return [
                Send(
                    d["agent_name"],
                    {
                        **state,
                        "current_delegation": d,
                    },
                )
                for d in delegations
            ]
        if action == "request_approval":
            return "approval_checkpoint"
        if action == "recover_from_error":
            return "error_recovery"
        return "result_validation"

    def _make_agent_node(self, agent_name: str):
        def _node(state: OrbitSupervisorState) -> dict[str, Any]:
            agent = self._agents[agent_name]
            delegation = state.get("current_delegation") or {}
            instruction = delegation.get("subtask_instruction") or state["user_input"]

            # Pass compact recent conversation turns & uploaded file names + sequential agent outputs
            prior_context = [
                {
                    "agent": r.get("agent_name"),
                    "summary": str(r.get("summary", ""))[:300],
                    "findings": r.get("findings", [])[:4],
                    "sources": r.get("sources", [])[:4],
                }
                for r in state.get("agent_results", [])
                if r.get("status") != "failed"
            ]
            recent_turns = [
                {
                    "role": m.type,
                    "content": (
                        m.content if isinstance(m.content, str) else str(m.content)
                    )[:160],
                }
                for m in state.get("messages", [])[-4:-1]
                if getattr(m, "content", None)
            ]
            uploaded_docs = [d.filename for d in self._rag.list_documents(state["user_id"])]

            chosen_model = state.get("selected_model") or self._settings.orbit_default_model
            fb_model = (
                self._settings.orbit_default_model
                if chosen_model == self._settings.orbit_fallback_model
                else self._settings.orbit_fallback_model
            )
            ctx: dict[str, Any] = {
                "preferred_model": chosen_model,
                "preferred_fallback_model": fb_model,
                "preferred_max_tokens": state.get("selected_max_tokens") or 1024,
                "preferred_max_iterations": state.get("selected_max_iterations") or 4,
            }
            if prior_context:
                ctx["prior_agent_results"] = prior_context
            if recent_turns:
                ctx["recent_conversation"] = recent_turns
            if uploaded_docs:
                ctx["uploaded_documents"] = uploaded_docs
            if agent_name == "action_agent" and self._connectors is not None:
                enabled_conns = self._connectors.get_enabled_connector_names(state["user_id"])
                if enabled_conns:
                    ctx["enabled_connectors"] = enabled_conns

            res = agent.run(
                AgentRunRequest(
                    user_id=state["user_id"],
                    instruction=instruction,
                    context=ctx,
                    reference_date=state["reference_date"],
                    max_iterations=int(state.get("selected_max_iterations") or 4),
                    reasoning_effort=state.get("reasoning_effort", "auto"),
                )
            )
            updates: dict[str, Any] = {
                "agent_results": [res.model_dump(mode="json")],
                "trace": [f"{agent_name}:{res.status}"],
            }
            if res.status == "failed":
                updates["errors"] = [f"{agent_name}: {res.summary}"]
            return updates

        return _node

    def _approval_checkpoint_node(self, state: OrbitSupervisorState) -> dict[str, Any]:
        payload = state.get("approval_payload") or {
            "reason": "Human confirmation required before external execution.",
        }
        # Pauses LangGraph execution and persists checkpoint until Command(resume=...)
        human_decision = interrupt(payload)
        approved = bool(
            human_decision.get("approved")
            if isinstance(human_decision, dict)
            else human_decision
        )
        note = (
            human_decision.get("note")
            if isinstance(human_decision, dict)
            else None
        )
        return {
            "approval_resolution": {
                "approved": approved,
                "note": note,
            },
            "trace": [f"approval_checkpoint({'approved' if approved else 'rejected'})"],
        }

    @staticmethod
    def _humanize_failure_message(
        errors: list[str],
        *,
        partial_summaries: list[str] | None = None,
    ) -> str:
        """Convert technical agent/API failure strings into clear, ChatGPT-style English prose."""
        combined = " \n ".join(str(e) for e in errors if e).lower()
        reasons: list[str] = []

        if "invalid_api_key" in combined or "invalid api key" in combined or "401" in combined:
            reasons.append(
                "The AI service rejected the configured API key. Please check your `GROQ_API_KEY` in `.env` and restart the backend server."
            )
        if "rate_limit_exceeded" in combined or "429" in combined or "tokens per day" in combined or "tokens per minute" in combined:
            reasons.append(
                "The AI model temporarily reached its usage rate limit. Waiting a few minutes or switching models will restore normal responses."
            )
        if "timed out" in combined or "timeout" in combined:
            reasons.append(
                "One or more steps took longer than expected and timed out while gathering information."
            )
        if "403" in combined or "forbidden" in combined:
            reasons.append(
                "An external website blocked automated reading while collecting extra background context."
            )
        if "unreachable" in combined or "connection" in combined or "connect" in combined:
            reasons.append(
                "An external service or network endpoint could not be reached right now."
            )
        if "tavily" in combined:
            reasons.append(
                "Live web search could not complete cleanly right now."
            )

        if not reasons:
            reasons.append(
                "One of the background assistant steps ran into an unexpected snag before completing your request."
            )

        if len(reasons) == 1:
            intro = f"I ran into a problem while working on that: {reasons[0]}"
        else:
            bullets = "\n".join(f"- {r}" for r in reasons)
            intro = (
                "I ran into a few issues while working on your request, so I couldn't finish everything cleanly:\n\n"
                f"{bullets}"
            )

        partials = [s.strip() for s in (partial_summaries or []) if s and s.strip()]
        if partials:
            partial_text = "\n\n".join(partials)
            return f"{intro}\n\nHere is what I was still able to put together:\n\n{partial_text}"

        return f"{intro}\n\nPlease try again in a moment, or rephrase your question if you'd like me to focus on a narrower part."

    def _error_recovery_node(self, state: OrbitSupervisorState) -> dict[str, Any]:
        errors = list(state.get("errors", []))
        partial = [
            str(r.get("summary", ""))
            for r in state.get("agent_results", [])
            if r.get("status") != "failed" and r.get("summary")
        ]
        if not errors:
            errors = [
                str(r.get("summary", ""))
                for r in state.get("agent_results", [])
                if r.get("status") == "failed" and r.get("summary")
            ]
        msg = self._humanize_failure_message(errors, partial_summaries=partial)
        return {
            "status": "failed" if not partial else "completed",
            "validation_summary": msg,
            "trace": ["error_recovery"],
        }

    def _result_validation_node(self, state: OrbitSupervisorState) -> dict[str, Any]:
        results = state.get("agent_results", [])
        errors = state.get("errors", [])
        approval_res = state.get("approval_resolution")
        plan = state.get("task_plan", {})

        all_sources: list[str] = []
        seen_sources: set[str] = set()
        for r in results:
            for src in r.get("sources", []):
                if src and src not in seen_sources:
                    seen_sources.add(src)
                    all_sources.append(src)

        if state.get("status") == "failed" and not any(
            r.get("status") != "failed" for r in results
        ):
            failed_msgs = list(errors) + [
                str(r.get("summary", ""))
                for r in results
                if r.get("status") == "failed" and r.get("summary")
            ]
            final_text = state.get("validation_summary") or self._humanize_failure_message(
                failed_msgs
            )
            return {
                "status": "failed",
                "validation_summary": final_text,
                "final_response": final_text,
                "trace": ["result_validation(failed)"],
            }

        # Handle approval-resolved runs clearly (and execute queued connector mutations when approved)
        if approval_res is not None:
            approved = approval_res.get("approved", False)
            note = approval_res.get("note")
            connector_exec_lines: list[str] = []
            if self._connectors is not None:
                if approved:
                    for ex in self._connectors.execute_pending_approvals(
                        state["user_id"], note=note
                    ):
                        if ex.get("ok"):
                            connector_exec_lines.append(f"✅ Executed: {ex.get('summary')}")
                        else:
                            connector_exec_lines.append(
                                f"⚠️ Failed ({ex.get('summary')}): {ex.get('error')}"
                            )
                else:
                    self._connectors.reject_pending_approvals(state["user_id"])

            action_summaries = [
                r.get("summary", "")
                for r in results
                if r.get("status") != "failed"
            ]
            status_word = "APPROVED" if approved else "REJECTED"
            note_part = f" Note: {note}" if note else ""
            details_lines = connector_exec_lines or [f"- {s}" for s in action_summaries if s]
            final_text = (
                f"Human approval decision recorded: **{status_word}**.{note_part}\n\n"
                + "\n".join(details_lines)
            )
            return {
                "status": "completed",
                "validation_summary": f"Approval {status_word.lower()} and workflow finalized.",
                "final_response": final_text,
                "trace": ["result_validation(approval_resolved)"],
            }

        # Direct conversational/memory-recall path (no specialist tool results needed)
        if not results:
            mem = state.get("memory_context", {})
            compact_mem = {
                "preferences": mem.get("preferences", {}),
                "active_projects": (mem.get("active_projects") or [])[:3],
                "remembered_facts": (mem.get("remembered_facts") or [])[:4],
                "relevant_memories": [
                    m.get("content", m) if isinstance(m, dict) else m
                    for m in (mem.get("relevant_memories") or [])[:4]
                ],
            }
            recent_turns = state.get("messages", [])[-6:]
            chosen_model = state.get("selected_model") or self._settings.orbit_default_model
            fb_model = (
                self._settings.orbit_default_model
                if chosen_model == self._settings.orbit_fallback_model
                else self._settings.orbit_fallback_model
            )
            max_toks = max(768, min(1536, int(state.get("selected_max_tokens") or 768)))
            groq_reasoning = "medium" if state.get("reasoning_effort") == "high" else "low"
            t0 = time.perf_counter()
            try:
                ai_msg, used_model, fb_used = self._llm_factory.invoke_with_fallback(
                    [
                        SystemMessage(
                            content=(
                                "You are ORBIT. Answer concisely and accurately using conversation "
                                f"history and remembered user context: {compact_mem}"
                            )
                        ),
                        *recent_turns,
                    ],
                    config=LLMConfig(
                        model=chosen_model,
                        temperature=0.3,
                        max_tokens=max_toks,
                        reasoning_effort=groq_reasoning,
                    ),
                    fallback_model=fb_model,
                )
                self._middleware.record_llm_call(
                    agent_name="direct_chat",
                    user_id=state["user_id"],
                    ai_message=ai_msg,
                    model_used=used_model,
                    fallback_used=fb_used,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    prompt_fallback_text=state["user_input"],
                )
                final_text = (
                    ai_msg.content
                    if isinstance(ai_msg.content, str)
                    else str(ai_msg.content)
                ).strip()
                if not final_text:
                    final_text = (
                        "I couldn't produce a complete response within that token budget. "
                        "Please try asking again or switch Thinking effort to Balanced/Auto."
                    )
                status = "completed"
            except Exception as exc:
                final_text = f"Unable to generate response: {exc}"
                status = "failed"
            return {
                "status": status,
                "validation_summary": "Direct conversational synthesis validated.",
                "final_response": final_text,
                "trace": ["result_validation(direct)"],
            }

        # Single successful specialist result -> use directly or synthesize cleanly
        successful = [r for r in results if r.get("status") != "failed"]
        if results and not successful:
            failed_msgs = list(errors) + [
                str(r.get("summary", ""))
                for r in results
                if r.get("status") == "failed" and r.get("summary")
            ]
            final_text = state.get("validation_summary") or self._humanize_failure_message(
                failed_msgs
            )
            return {
                "status": "failed",
                "validation_summary": final_text,
                "final_response": final_text,
                "trace": ["result_validation(all_failed)"],
            }
        if len(successful) == 1 and not errors:
            only = successful[0]
            raw_answer = str((only.get("metadata") or {}).get("raw_answer", "")).strip()
            findings_block = (
                "\n".join(f"- {f}" for f in only.get("findings", []))
                if only.get("findings")
                else ""
            )
            summary_text = only.get("summary", "")
            if only.get("agent_name") == "content_agent" and len(raw_answer) > len(summary_text):
                final_text = raw_answer
            else:
                final_text = summary_text
                if findings_block and findings_block not in final_text:
                    final_text = f"{final_text}\n\n{findings_block}"
            if not str(final_text).strip():
                final_text = "I completed the task, though no detailed text was returned. Please ask a follow-up question if you'd like more detail."
            return {
                "status": "completed",
                "validation_summary": f"Validated single-agent output from {only.get('agent_name')}.",
                "final_response": final_text,
                "trace": ["result_validation(single)"],
            }

        # Multi-agent aggregation synthesis
        digest = [
            {
                "agent": r.get("agent_name"),
                "status": r.get("status"),
                "summary": r.get("summary"),
                "findings": r.get("findings", []),
                "sources": r.get("sources", []),
            }
            for r in results
        ]
        chosen_model = state.get("selected_model") or self._settings.orbit_default_model
        fb_model = (
            self._settings.orbit_default_model
            if chosen_model == self._settings.orbit_fallback_model
            else self._settings.orbit_fallback_model
        )
        max_toks = min(1536, int(state.get("selected_max_tokens") or 1536))
        t0 = time.perf_counter()
        try:
            ai_msg, used_model, fb_used = self._llm_factory.invoke_with_fallback(
                [
                    SystemMessage(
                        content=(
                            "Synthesize a unified, accurate final response for the user from the "
                            "specialist agent outputs below in natural, ChatGPT-style conversational prose. "
                            "Cite only sources actually listed in the outputs. If any step failed or was "
                            "incomplete, mention it naturally in plain English without exposing raw JSON, "
                            "Python lists, dictionaries, or raw error codes."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"User request: {state['user_input']}\n"
                            f"TaskPlan subtasks: {plan.get('subtasks', [])}\n"
                            f"Specialist outputs: {digest}\n"
                            f"Errors: {errors}"
                        )
                    ),
                ],
                config=LLMConfig(
                    model=chosen_model,
                    temperature=0.2,
                    max_tokens=max_toks,
                ),
                fallback_model=fb_model,
            )
            self._middleware.record_llm_call(
                agent_name="supervisor_synthesis",
                user_id=state["user_id"],
                ai_message=ai_msg,
                model_used=used_model,
                fallback_used=fb_used,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                prompt_fallback_text=state["user_input"],
            )
            final_text = (
                ai_msg.content
                if isinstance(ai_msg.content, str)
                else str(ai_msg.content)
            )
        except Exception:
            final_text = "\n\n".join(
                str(r.get("summary", "")) for r in successful if r.get("summary")
            )

        return {
            "status": "completed",
            "validation_summary": f"Aggregated {len(successful)} specialist outputs ({len(errors)} errors).",
            "final_response": final_text,
            "trace": ["result_validation(multi)"],
        }

    @staticmethod
    def _derive_thread_title(user_input: str, objective: str | None = None) -> str:
        """Produce a concise ChatGPT-style thread title from the user's intent/prompt."""
        cleaned = re.sub(
            r"\[User attached document\(s\):[^\]]*\]",
            "",
            user_input,
            flags=re.IGNORECASE,
        )
        cleaned = " ".join(cleaned.strip().split())
        source = cleaned if len(cleaned) >= 4 else (objective or "New chat").strip()
        if len(source) <= 44:
            return source
        truncated = source[:44].rsplit(" ", 1)[0].strip()
        return f"{truncated or source[:44]}..."

    def _persist_memory_node(self, state: OrbitSupervisorState) -> dict[str, Any]:
        objective = state.get("task_plan", {}).get("objective", "")
        chat_title = self._derive_thread_title(state["user_input"], objective=objective)
        if state.get("status") == "failed":
            self._memory.threads.upsert_thread(
                user_id=state["user_id"],
                session_id=state["session_id"],
                title=chat_title,
                message_count=len(state.get("messages", [])) + 1,
                activate=True,
            )
            return {"trace": ["persist_memory(skipped_ltm_on_failure)"]}

        updated = self._memory.extract_and_update(
            user_id=state["user_id"],
            user_input=state["user_input"],
            objective=objective,
            assistant_reply=state.get("final_response", ""),
            session_id=state.get("session_id"),
            thread_title=chat_title,
        )
        self._memory.threads.upsert_thread(
            user_id=state["user_id"],
            session_id=state["session_id"],
            title=chat_title,
            message_count=len(state.get("messages", [])) + 1,
            activate=True,
        )
        return {
            "memory_context": updated.model_dump(mode="json"),
            "messages": [AIMessage(content=state.get("final_response", ""))],
            "trace": ["persist_memory"],
        }

    def run(self, request: WorkflowRunRequest) -> WorkflowRunResponse:
        """Execute a full supervised multi-agent workflow turn guarded by middleware."""
        uid, cleaned_msg = self._middleware.validation.validate_and_sanitize(
            user_id=request.user_id,
            text=request.message,
        )
        safety_res = self._middleware.safety.check_input(cleaned_msg)
        if not safety_res.allowed:
            raise RequestValidationError(
                "; ".join(safety_res.flagged_reasons) or "Blocked by safety policy."
            )
        self._middleware.budgets.check_request_budget(
            text=cleaned_msg,
            model_name=self._settings.orbit_default_model,
        )

        ref_date = request.reference_date or date.today().isoformat()
        thread_id = self._memory.build_thread_id(uid, request.session_id)
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": max(15, request.max_steps * 4),
        }

        initial_state: OrbitSupervisorState = {
            "messages": [HumanMessage(content=cleaned_msg)],
            "user_id": uid,
            "session_id": request.session_id,
            "thread_id": thread_id,
            "user_input": cleaned_msg,
            "reference_date": ref_date,
            "reasoning_effort": request.reasoning_effort,
            "selected_model": self._settings.orbit_default_model,
            "selected_max_tokens": 1024,
            "selected_max_iterations": 4,
            "selected_read_max_chars": 2800,
            "max_steps": request.max_steps,
            "step_count": 0,
            "memory_context": {},
            "sentiment": {},
            "classification": {},
            "task_plan": {},
            "supervisor_action": "",
            "pending_delegations": [],
            "current_delegation": {},
            "agent_results": [{"__reset__": True}],
            "errors": ["__RESET__"],
            "trace": ["__RESET__"],
            "approval_payload": None,
            "approval_resolution": None,
            "validation_summary": "",
            "final_response": "",
            "status": "completed",
        }

        raw_result = self._graph.invoke(initial_state, config=config)
        return self._format_response(request.user_id, request.session_id, thread_id, raw_result)

    def resume(self, request: WorkflowResumeRequest) -> WorkflowRunResponse:
        """Resume an approval-interrupted workflow thread with human decision."""
        thread_id = self._memory.build_thread_id(request.user_id, request.session_id)
        config = {"configurable": {"thread_id": thread_id}}
        raw_result = self._graph.invoke(
            Command(resume={"approved": request.approved, "note": request.note}),
            config=config,
        )
        return self._format_response(request.user_id, request.session_id, thread_id, raw_result)

    def get_state(self, user_id: str, session_id: str) -> WorkflowStateResponse:
        """Inspect persisted LangGraph workflow checkpoint and pending interrupts."""
        thread_id = self._memory.build_thread_id(user_id, session_id)
        snapshot = self._graph.get_state({"configurable": {"thread_id": thread_id}})
        values = snapshot.values or {}
        pending_interrupt: dict[str, Any] | None = None
        if snapshot.tasks:
            for task in snapshot.tasks:
                if getattr(task, "interrupts", None):
                    pending_interrupt = {"value": task.interrupts[0].value}
                    break

        return WorkflowStateResponse(
            user_id=user_id,
            session_id=session_id,
            thread_id=thread_id,
            is_interrupted=pending_interrupt is not None,
            pending_interrupt=pending_interrupt,
            message_count=len(values.get("messages", [])),
            step_count=int(values.get("step_count", 0)),
            trace=list(values.get("trace", [])),
            agent_results_count=len(values.get("agent_results", [])),
            last_final_response=values.get("final_response") or None,
        )

    def _format_response(
        self,
        user_id: str,
        session_id: str,
        thread_id: str,
        raw_state: dict[str, Any],
    ) -> WorkflowRunResponse:
        interrupts = raw_state.get("__interrupt__")
        agent_results = [
            AgentResult(**r)
            for r in raw_state.get("agent_results", [])
            if isinstance(r, dict) and "agent_name" in r
        ]
        all_sources: list[str] = []
        seen: set[str] = set()
        for r in agent_results:
            for src in r.sources:
                if src and src not in seen:
                    seen.add(src)
                    all_sources.append(src)

        sentiment = (
            SentimentResult(**raw_state["sentiment"])
            if raw_state.get("sentiment")
            else None
        )
        classification = (
            IntentResult(**raw_state["classification"])
            if raw_state.get("classification")
            else None
        )
        task_plan = (
            TaskPlan(**raw_state["task_plan"])
            if raw_state.get("task_plan")
            else None
        )
        mem_snap = (
            UserMemoryProfile(**raw_state["memory_context"])
            if raw_state.get("memory_context")
            else self._memory.get_profile(user_id)
        )

        if interrupts:
            pending_val = interrupts[0].value
            return WorkflowRunResponse(
                user_id=user_id,
                session_id=session_id,
                thread_id=thread_id,
                status="awaiting_approval",
                sentiment=sentiment,
                classification=classification,
                task_plan=task_plan,
                agent_results=agent_results,
                trace=list(raw_state.get("trace", [])),
                pending_approval=pending_val
                if isinstance(pending_val, dict)
                else {"value": pending_val},
                approval_resolution=raw_state.get("approval_resolution"),
                validation_summary="Paused at human approval checkpoint.",
                final_response="Execution paused pending human approval.",
                sources=all_sources,
                step_count=int(raw_state.get("step_count", 0)),
                memory_snapshot=mem_snap,
                reasoning_effort=str(raw_state.get("reasoning_effort", "auto")),
                selected_model=raw_state.get("selected_model"),
            )

        return WorkflowRunResponse(
            user_id=user_id,
            session_id=session_id,
            thread_id=thread_id,
            status=raw_state.get("status", "completed"),
            sentiment=sentiment,
            classification=classification,
            task_plan=task_plan,
            agent_results=agent_results,
            trace=list(raw_state.get("trace", [])),
            pending_approval=None,
            approval_resolution=raw_state.get("approval_resolution"),
            validation_summary=raw_state.get("validation_summary", ""),
            final_response=raw_state.get("final_response", ""),
            sources=all_sources,
            step_count=int(raw_state.get("step_count", 0)),
            memory_snapshot=mem_snap,
            reasoning_effort=str(raw_state.get("reasoning_effort", "auto")),
            selected_model=raw_state.get("selected_model"),
        )
