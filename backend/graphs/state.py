"""Shared LangGraph workflow state with turn-resetting parallel-safe reducers."""

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def turn_list_reducer(existing: list[Any] | None, incoming: list[Any] | None) -> list[Any]:
    """Accumulate per-turn items (safe across parallel Send branches) and reset on new turns."""
    prev = list(existing or [])
    inc = list(incoming or [])
    if inc and isinstance(inc[0], dict) and inc[0].get("__reset__"):
        return inc[1:]
    if inc and inc[0] == "__RESET__":
        return inc[1:]
    return [*prev, *inc]


class OrbitSupervisorState(TypedDict):
    """Shared state coordinated by the Phase 6 LangGraph Supervisor."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    session_id: str
    thread_id: str
    user_input: str
    reference_date: str
    reasoning_effort: str
    selected_model: str
    selected_max_tokens: int
    selected_max_iterations: int
    selected_read_max_chars: int
    max_steps: int
    step_count: int
    memory_context: dict[str, Any]
    sentiment: dict[str, Any]
    classification: dict[str, Any]
    task_plan: dict[str, Any]
    supervisor_action: str
    pending_delegations: list[dict[str, Any]]
    current_delegation: dict[str, Any]
    agent_results: Annotated[list[dict[str, Any]], turn_list_reducer]
    errors: Annotated[list[str], turn_list_reducer]
    trace: Annotated[list[str], turn_list_reducer]
    approval_payload: dict[str, Any] | None
    approval_resolution: dict[str, Any] | None
    validation_summary: str
    final_response: str
    status: str
