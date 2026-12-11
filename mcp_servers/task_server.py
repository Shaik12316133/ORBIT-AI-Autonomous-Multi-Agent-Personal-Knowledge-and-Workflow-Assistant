"""ORBIT MCP Task Server exposing user-isolated task management tools."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from mcp.server.mcpserver import MCPServer

if TYPE_CHECKING:
    from backend.tools.action_tools import ActionStore


class _StandaloneTaskStore:
    """Lightweight JSON-backed task store for fast stdio MCP server startup."""

    def __init__(self, persist_path: Path | None = None) -> None:
        self._lock = RLock()
        self._persist_path = persist_path
        self._tasks: dict[tuple[str, str], dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self._persist_path is None or not self._persist_path.exists():
            return
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
            for item in raw.get("tasks", []):
                uid = str(item["user_id"])
                tid = str(item["task_id"])
                self._tasks[(uid, tid)] = dict(item)
        except Exception:
            pass

    def _save(self) -> None:
        if self._persist_path is None:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {"tasks": list(self._tasks.values())}
        self._persist_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def create(
        self,
        *,
        user_id: str,
        title: str,
        priority: Literal["low", "medium", "high"],
        due_date: str | None,
        actions: list[str],
        requires_approval: bool,
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        record = {
            "task_id": f"task_{uuid4().hex[:12]}",
            "user_id": user_id,
            "title": title,
            "priority": priority,
            "due_date": due_date,
            "actions": actions,
            "requires_approval": requires_approval,
            "status": "pending",
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._tasks[(user_id, record["task_id"])] = record
        self._save()
        return dict(record)

    def update_status(self, user_id: str, task_id: str, status: str) -> dict[str, Any]:
        with self._lock:
            item = self._tasks.get((user_id, task_id))
            if item is None:
                raise KeyError(f"Task '{task_id}' not found for user '{user_id}'.")
            updated = {**item, "status": status, "updated_at": datetime.now(UTC).isoformat()}
            self._tasks[(user_id, task_id)] = updated
        self._save()
        return dict(updated)

    def list_tasks(self, user_id: str, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = [dict(t) for (uid, _), t in self._tasks.items() if uid == user_id]
        if status:
            items = [t for t in items if t["status"] == status]
        return sorted(items, key=lambda t: str(t["created_at"]), reverse=True)


def create_task_mcp_server(
    *,
    action_store: ActionStore | None = None,
    persist_path: str | Path | None = None,
) -> MCPServer:
    """Create the ORBIT Task MCPServer exposing task CRUD tools scoped by user_id."""
    env_path = os.environ.get("ORBIT_MCP_TASK_STORE_PATH")
    resolved_persist = (
        Path(persist_path)
        if persist_path is not None
        else (Path(env_path) if env_path else None)
    )
    standalone_store = None if action_store is not None else _StandaloneTaskStore(resolved_persist)

    mcp = MCPServer(
        name="orbit-task-server",
        instructions=(
            "User-isolated personal task management MCP server. "
            "Does not provide shell, filesystem, or unapproved email sending tools."
        ),
    )

    @mcp.tool(
        name="create_task",
        description="Create a structured user task with priority, optional due date, and action steps.",
    )
    def create_task(
        user_id: str,
        title: str,
        priority: Literal["low", "medium", "high"] = "medium",
        due_date: str | None = None,
        actions: list[str] | None = None,
        requires_approval: bool = False,
    ) -> dict[str, Any]:
        uid = user_id.strip()
        cleaned_title = title.strip()
        if not uid or not cleaned_title:
            raise ValueError("user_id and title are required.")

        if action_store is not None:
            from backend.schemas.agents import TaskRecord

            record = TaskRecord(
                user_id=uid,
                title=cleaned_title,
                priority=priority,
                due_date=due_date,
                actions=list(actions or []),
                requires_approval=requires_approval,
            )
            saved = action_store.add_task(record).model_dump(mode="json")
        else:
            assert standalone_store is not None
            saved = standalone_store.create(
                user_id=uid,
                title=cleaned_title,
                priority=priority,
                due_date=due_date,
                actions=list(actions or []),
                requires_approval=requires_approval,
            )
        return {"ok": True, "task": saved}

    @mcp.tool(
        name="update_task",
        description="Update the status of an existing task owned by user_id.",
    )
    def update_task(
        user_id: str,
        task_id: str,
        status: Literal["pending", "in_progress", "completed", "cancelled"],
    ) -> dict[str, Any]:
        uid = user_id.strip()
        tid = task_id.strip()
        if not uid or not tid:
            raise ValueError("user_id and task_id are required.")
        if action_store is not None:
            updated = action_store.update_task_status(uid, tid, status).model_dump(mode="json")
        else:
            assert standalone_store is not None
            updated = standalone_store.update_status(uid, tid, status)
        return {"ok": True, "task": updated}

    @mcp.tool(
        name="list_tasks",
        description="List tasks belonging strictly to user_id, optionally filtered by status.",
    )
    def list_tasks(
        user_id: str,
        status: Literal["pending", "in_progress", "completed", "cancelled"] | None = None,
    ) -> dict[str, Any]:
        uid = user_id.strip()
        if not uid:
            raise ValueError("user_id is required.")
        if action_store is not None:
            items = [t.model_dump(mode="json") for t in action_store.list_tasks(uid, status=status)]
        else:
            assert standalone_store is not None
            items = standalone_store.list_tasks(uid, status=status)
        return {
            "ok": True,
            "user_id": uid,
            "count": len(items),
            "tasks": items,
        }

    @mcp.tool(
        name="complete_task",
        description="Mark a task owned by user_id as completed.",
    )
    def complete_task(user_id: str, task_id: str) -> dict[str, Any]:
        uid = user_id.strip()
        tid = task_id.strip()
        if not uid or not tid:
            raise ValueError("user_id and task_id are required.")
        if action_store is not None:
            updated = action_store.update_task_status(uid, tid, "completed").model_dump(mode="json")
        else:
            assert standalone_store is not None
            updated = standalone_store.update_status(uid, tid, "completed")
        return {"ok": True, "task": updated}

    return mcp


def main() -> None:
    """Run ORBIT Task MCP Server over stdio transport."""
    server = create_task_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
