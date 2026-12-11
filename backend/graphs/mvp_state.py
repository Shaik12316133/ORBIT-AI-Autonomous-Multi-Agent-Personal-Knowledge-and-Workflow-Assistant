"""Shared LangGraph state schema for the ORBIT MVP orchestrator."""

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class OrbitMVPState(TypedDict):
    """Universal workflow state persisted per user:session thread via LangGraph."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    session_id: str
    thread_id: str
    user_input: str
    reference_date: str
    memory_context: dict[str, Any]
    sentiment: dict[str, Any]
    classification: dict[str, Any]
    task_plan: dict[str, Any]
    active_route: str
    pipeline_outputs: list[dict[str, Any]]
    pipeline_trace: list[str]
    requires_approval: bool
    final_response: str
    model_used: str
    fallback_used: bool
