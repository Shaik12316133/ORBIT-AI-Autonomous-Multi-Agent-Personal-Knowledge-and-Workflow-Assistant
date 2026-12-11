"""Official Model Context Protocol (MCP) servers for ORBIT AI.

Keep package initialization lightweight so running any single server module
via ``python -m mcp_servers.<name>_server`` starts quickly without eagerly
loading heavy dependencies from sibling servers.
"""

__all__ = [
    "create_knowledge_mcp_server",
    "create_research_mcp_server",
    "create_task_mcp_server",
]


def __getattr__(name: str):
    if name == "create_knowledge_mcp_server":
        from mcp_servers.knowledge_server import create_knowledge_mcp_server

        return create_knowledge_mcp_server
    if name == "create_research_mcp_server":
        from mcp_servers.research_server import create_research_mcp_server

        return create_research_mcp_server
    if name == "create_task_mcp_server":
        from mcp_servers.task_server import create_task_mcp_server

        return create_task_mcp_server
    raise AttributeError(f"module 'mcp_servers' has no attribute {name!r}")
