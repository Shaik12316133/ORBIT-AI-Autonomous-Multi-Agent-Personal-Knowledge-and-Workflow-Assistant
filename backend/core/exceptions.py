"""Domain-specific exception hierarchy for ORBIT AI."""


class OrbitError(Exception):
    """Base exception for ORBIT application errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "orbit_error",
        status_code: int = 500,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class UnsupportedProviderError(OrbitError):
    """Raised when an unknown LLM provider name is requested."""

    def __init__(self, provider: str, available: list[str]) -> None:
        super().__init__(
            f"Unsupported LLM provider '{provider}'. Registered providers: {available}",
            code="unsupported_provider",
            status_code=400,
        )


class ProviderNotConfiguredError(OrbitError):
    """Raised when a provider is registered but missing required credentials or config."""

    def __init__(self, provider: str, detail: str) -> None:
        super().__init__(
            f"LLM provider '{provider}' is not configured: {detail}",
            code="provider_not_configured",
            status_code=503,
        )


class LLMInvocationError(OrbitError):
    """Raised when calling an upstream LLM provider fails."""

    def __init__(self, provider: str, detail: str) -> None:
        super().__init__(
            f"LLM invocation failed for provider '{provider}': {detail}",
            code="llm_invocation_failed",
            status_code=502,
        )


class PromptTemplateError(OrbitError):
    """Raised when a prompt template lookup or formatting fails."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            f"Prompt template error: {detail}",
            code="prompt_template_error",
            status_code=400,
        )


class SessionNotFoundError(OrbitError):
    """Raised when a requested conversation session does not exist for the user."""

    def __init__(self, session_id: str) -> None:
        super().__init__(
            f"Conversation session '{session_id}' was not found.",
            code="session_not_found",
            status_code=404,
        )


class TokenBudgetExceededError(OrbitError):
    """Raised when a session or request exceeds configured token limits."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            detail,
            code="token_budget_exceeded",
            status_code=429,
        )


class ClassificationError(OrbitError):
    """Raised when classification or structured planning fails unrecoverably."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            f"Classification or planning failed: {detail}",
            code="classification_error",
            status_code=502,
        )


class DocumentIngestionError(OrbitError):
    """Raised when reading, parsing, or indexing an uploaded document fails."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            f"Document ingestion failed: {detail}",
            code="document_ingestion_error",
            status_code=400,
        )


class DocumentNotFoundError(OrbitError):
    """Raised when a requested document does not exist for the user."""

    def __init__(self, doc_id: str) -> None:
        super().__init__(
            f"Document '{doc_id}' was not found.",
            code="document_not_found",
            status_code=404,
        )


class MemoryNotFoundError(OrbitError):
    """Raised when a requested long-term memory item does not exist for the user."""

    def __init__(self, memory_id: str) -> None:
        super().__init__(
            f"Memory item '{memory_id}' was not found.",
            code="memory_not_found",
            status_code=404,
        )


class RequestValidationError(OrbitError):
    """Raised by validation middleware when request inputs violate safety or size bounds."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            detail,
            code="request_validation_error",
            status_code=400,
        )


class ExecutionTimeoutError(OrbitError):
    """Raised when an agent or workflow exceeds its configured execution timeout."""

    def __init__(self, target: str, timeout_seconds: float) -> None:
        super().__init__(
            f"Execution of '{target}' timed out after {timeout_seconds:.2f}s.",
            code="execution_timeout",
            status_code=504,
        )


class ToolExecutionLimitError(OrbitError):
    """Raised when an agent exceeds its maximum allowed tool calls per run."""

    def __init__(self, tool_name: str, limit: int) -> None:
        super().__init__(
            f"Tool execution limit ({limit}) reached before executing '{tool_name}'.",
            code="tool_execution_limit_exceeded",
            status_code=429,
        )


class MCPConnectionError(OrbitError):
    """Raised when connecting to or communicating with an MCP server fails."""

    def __init__(self, server_name: str, detail: str) -> None:
        super().__init__(
            f"MCP server '{server_name}' connection/execution failed: {detail}",
            code="mcp_connection_error",
            status_code=502,
        )


class MCPPermissionError(OrbitError):
    """Raised when an MCP tool invocation violates permission or security policy."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            detail,
            code="mcp_permission_denied",
            status_code=403,
        )


class MCPToolValidationError(OrbitError):
    """Raised when MCP tool arguments fail schema or safety validation."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            detail,
            code="mcp_tool_validation_error",
            status_code=400,
        )
