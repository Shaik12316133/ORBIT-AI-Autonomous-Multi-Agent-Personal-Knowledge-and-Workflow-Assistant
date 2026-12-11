"""API routes for thread switching, checkpoint history, and long-term user memory."""

from fastapi import APIRouter, Depends, Query

from backend.api.dependencies import get_universal_state_memory
from backend.memory.state_memory import UniversalStateMemory
from backend.schemas.memory import (
    CreateMemoryRequest,
    LongTermMemoryRecord,
    MemoryCategory,
    MemorySearchHit,
    MemorySearchRequest,
    ThreadHistoryResponse,
    ThreadRecord,
    UpdateMemoryRequest,
)

router = APIRouter(prefix="/api/v1/memory", tags=["Memory & Persistence"])


@router.get("/threads", response_model=list[ThreadRecord])
def list_user_threads(
    user_id: str = Query(..., min_length=1, max_length=128),
    memory: UniversalStateMemory = Depends(get_universal_state_memory),
) -> list[ThreadRecord]:
    """List persisted conversation/workflow threads belonging strictly to user_id."""
    return memory.threads.list_threads(user_id)


@router.post("/threads/{session_id}/switch", response_model=ThreadRecord)
def switch_active_thread(
    session_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    memory: UniversalStateMemory = Depends(get_universal_state_memory),
) -> ThreadRecord:
    """Switch the active thread for user_id after verifying ownership."""
    return memory.threads.switch_active_thread(user_id, session_id)


@router.get("/threads/{session_id}/messages", response_model=ThreadHistoryResponse)
def get_persisted_thread_messages(
    session_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    memory: UniversalStateMemory = Depends(get_universal_state_memory),
) -> ThreadHistoryResponse:
    """Retrieve persisted messages and summary for a user-owned thread."""
    return memory.threads.get_thread_history(
        user_id, session_id, checkpointer=memory.checkpointer
    )


@router.post("/threads/{session_id}/summarize", response_model=ThreadRecord)
def summarize_persisted_thread(
    session_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    memory: UniversalStateMemory = Depends(get_universal_state_memory),
) -> ThreadRecord:
    """Summarize persisted messages in a thread and update its rolling summary."""
    return memory.threads.summarize_thread(
        user_id, session_id, checkpointer=memory.checkpointer
    )


@router.delete("/threads/{session_id}", status_code=204)
def delete_persisted_thread(
    session_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    memory: UniversalStateMemory = Depends(get_universal_state_memory),
) -> None:
    """Delete a user-owned thread and its persisted LangGraph checkpoints."""
    memory.threads.delete_thread(
        user_id, session_id, checkpointer=memory.checkpointer
    )


@router.post("/items", response_model=LongTermMemoryRecord, status_code=201)
def create_long_term_memory(
    request: CreateMemoryRequest,
    memory: UniversalStateMemory = Depends(get_universal_state_memory),
) -> LongTermMemoryRecord:
    """Store or deduplicate-update a long-term memory item for user_id."""
    return memory.long_term.create_or_upsert(request)


@router.get("/items", response_model=list[LongTermMemoryRecord])
def list_long_term_memories(
    user_id: str = Query(..., min_length=1, max_length=128),
    category: MemoryCategory | None = Query(default=None),
    memory: UniversalStateMemory = Depends(get_universal_state_memory),
) -> list[LongTermMemoryRecord]:
    """List durable long-term memories owned by user_id."""
    return memory.long_term.list_memories(user_id, category=category)


@router.post("/items/search", response_model=list[MemorySearchHit])
def search_long_term_memories(
    request: MemorySearchRequest,
    memory: UniversalStateMemory = Depends(get_universal_state_memory),
) -> list[MemorySearchHit]:
    """Retrieve semantically relevant long-term memories for user_id."""
    return memory.long_term.search_relevant(request)


@router.patch("/items/{memory_id}", response_model=LongTermMemoryRecord)
def update_long_term_memory(
    memory_id: str,
    request: UpdateMemoryRequest,
    memory: UniversalStateMemory = Depends(get_universal_state_memory),
) -> LongTermMemoryRecord:
    """Update a user-owned long-term memory item."""
    return memory.long_term.update_memory(memory_id, request)


@router.delete("/items/{memory_id}", response_model=LongTermMemoryRecord)
def delete_long_term_memory(
    memory_id: str,
    user_id: str = Query(..., min_length=1, max_length=128),
    memory: UniversalStateMemory = Depends(get_universal_state_memory),
) -> LongTermMemoryRecord:
    """Delete a user-owned long-term memory item."""
    return memory.long_term.delete_memory(user_id, memory_id)
