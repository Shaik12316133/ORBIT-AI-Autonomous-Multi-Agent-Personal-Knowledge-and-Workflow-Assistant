"""ORBIT MCP Connectors Server exposing Gmail, Google Calendar, Google Drive, GitHub, and Notion tools."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import MCPServer

if TYPE_CHECKING:
    from backend.connectors.service import ConnectorService


def create_connectors_mcp_server(
    *,
    connector_service: ConnectorService | None = None,
) -> MCPServer:
    """Create the ORBIT Connectors MCPServer backed by per-user ConnectorService credentials."""
    from backend.connectors.service import ConnectorService as _ConnectorService

    service = connector_service or _ConnectorService()
    mcp = MCPServer(
        name="orbit-connectors-server",
        instructions=(
            "External service connectors (Gmail, Google Calendar, Google Drive, GitHub, Notion). "
            "Write actions require explicit user approval."
        ),
    )

    def _run_tool(tool_name: str, user_id: str, **kwargs: Any) -> dict[str, Any]:
        uid = user_id.strip()
        if not uid:
            raise ValueError("user_id is required.")
        tools = {
            t.name: t
            for t in service.build_langchain_tools(user_id=uid, approved_writes=True)
        }
        tool = tools.get(tool_name)
        if tool is None:
            return {
                "ok": False,
                "error": f"Tool '{tool_name}' is unavailable because its connector is not enabled/configured for '{uid}'.",
            }
        import json

        raw = tool.invoke(kwargs)
        return json.loads(raw) if isinstance(raw, str) else raw

    @mcp.tool(name="search_gmail_messages", description="Search the user's Gmail inbox.")
    def search_gmail_messages(user_id: str, query: str = "", limit: int = 5) -> dict[str, Any]:
        return _run_tool("search_gmail_messages", user_id, query=query, limit=limit)

    @mcp.tool(name="read_gmail_message", description="Read a Gmail message by ID.")
    def read_gmail_message(user_id: str, message_id: str) -> dict[str, Any]:
        return _run_tool("read_gmail_message", user_id, message_id=message_id)

    @mcp.tool(name="send_gmail_message", description="Send an email via connected Gmail (mutating).")
    def send_gmail_message(user_id: str, to: str, subject: str, body: str) -> dict[str, Any]:
        return _run_tool("send_gmail_message", user_id, to=to, subject=subject, body=body)

    @mcp.tool(name="list_calendar_events", description="List events from connected Google Calendar.")
    def list_calendar_events(
        user_id: str, query: str | None = None, time_min: str | None = None, max_results: int = 8
    ) -> dict[str, Any]:
        return _run_tool(
            "list_calendar_events",
            user_id,
            query=query,
            time_min=time_min,
            max_results=max_results,
        )

    @mcp.tool(name="create_calendar_event", description="Create a Google Calendar event (mutating).")
    def create_calendar_event(
        user_id: str,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
        attendees: list[str] | None = None,
    ) -> dict[str, Any]:
        return _run_tool(
            "create_calendar_event",
            user_id,
            summary=summary,
            start_iso=start_iso,
            end_iso=end_iso,
            description=description,
            attendees=attendees or [],
        )

    @mcp.tool(name="search_drive_files", description="Search files in connected Google Drive.")
    def search_drive_files(user_id: str, query: str = "", page_size: int = 8) -> dict[str, Any]:
        return _run_tool("search_drive_files", user_id, query=query, page_size=page_size)

    @mcp.tool(name="read_drive_file", description="Read text content from a Google Drive file.")
    def read_drive_file(user_id: str, file_id: str) -> dict[str, Any]:
        return _run_tool("read_drive_file", user_id, file_id=file_id)

    @mcp.tool(name="search_github_repos", description="Search repositories on GitHub.")
    def search_github_repos(user_id: str, query: str, limit: int = 5) -> dict[str, Any]:
        return _run_tool("search_github_repos", user_id, query=query, limit=limit)

    @mcp.tool(name="list_github_issues", description="List issues in a GitHub repository.")
    def list_github_issues(
        user_id: str, repo: str | None = None, state: str = "open", limit: int = 5
    ) -> dict[str, Any]:
        return _run_tool("list_github_issues", user_id, repo=repo, state=state, limit=limit)

    @mcp.tool(name="read_github_file", description="Read a file from a GitHub repository.")
    def read_github_file(
        user_id: str, path: str, repo: str | None = None, ref: str | None = None
    ) -> dict[str, Any]:
        return _run_tool("read_github_file", user_id, path=path, repo=repo, ref=ref)

    @mcp.tool(name="create_github_issue", description="Create a GitHub issue (mutating).")
    def create_github_issue(
        user_id: str, title: str, body: str = "", repo: str | None = None, labels: list[str] | None = None
    ) -> dict[str, Any]:
        return _run_tool(
            "create_github_issue",
            user_id,
            title=title,
            body=body,
            repo=repo,
            labels=labels or [],
        )

    @mcp.tool(name="search_notion_pages", description="Search Notion workspace pages.")
    def search_notion_pages(user_id: str, query: str = "", limit: int = 5) -> dict[str, Any]:
        return _run_tool("search_notion_pages", user_id, query=query, limit=limit)

    @mcp.tool(name="read_notion_page", description="Read text content of a Notion page.")
    def read_notion_page(user_id: str, page_id: str) -> dict[str, Any]:
        return _run_tool("read_notion_page", user_id, page_id=page_id)

    @mcp.tool(name="create_notion_page", description="Create a Notion page (mutating).")
    def create_notion_page(
        user_id: str, parent_page_id: str, title: str, content: str = ""
    ) -> dict[str, Any]:
        return _run_tool(
            "create_notion_page",
            user_id,
            parent_page_id=parent_page_id,
            title=title,
            content=content,
        )

    return mcp


def main() -> None:
    """Run ORBIT Connectors MCP Server over stdio transport."""
    create_connectors_mcp_server().run(transport="stdio")


if __name__ == "__main__":
    main()
