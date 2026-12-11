# ORBIT AI — Developer Guide

## Repository Layout
```text
ORBIT/
├── legacy_course_code/       # Original course scripts preserved untouched for reference
├── backend/
│   ├── api/                  # FastAPI dependencies and versioned REST/SSE routers
│   ├── agents/               # Supervisor & specialist tool-using agents (Knowledge, Research, Action, Content)
│   ├── classifiers/          # HF NLI sentiment/intent classifiers & Pydantic StructuredTaskPlanner
│   ├── core/                 # Settings, secret-redacting logging, LLMFactory, TokenEngine, exceptions
│   ├── database/             # PostgreSQL ConnectionPool manager (psycopg3)
│   ├── evaluation/           # 35-case labeled dataset & OrbitEvaluationHarness
│   ├── graphs/               # OrbitMultiAgentWorkflow (Phase 6) & ArticleWritingWorkflow (Phase 9)
│   ├── memory/               # PostgresSaver checkpointer factory, ThreadManager, LongTermMemoryManager
│   ├── middleware/           # Decoupled validation, safety, budgets, timeouts, retry, summarization, fallback, telemetry
│   ├── prompts/              # PromptRegistry & SystemRole templates
│   ├── rag/                  # PDF/TXT/MD ingestion, HF-tokenizer chunking, Chroma, BM25+RRF+MMR+CrossEncoder
│   ├── schemas/              # All Pydantic v2 DTOs & contracts
│   ├── services/             # ChatService, ConversationManager, InputProcessingService, ORBITMCPClient, WorkspaceArtifactStore
│   ├── tools/                # build_validated_tool, SSRF research guard, ActionStore, content_tools, utility_tools
│   └── main.py               # FastAPI create_app() entrypoint & lifespan management
├── mcp_servers/              # Official mcp>=2.3.0 MCPServer processes (knowledge, research, task)
├── frontend/                 # Decoupled OrbitAPIClient (zero backend imports) & Streamlit workspace
├── scripts/                  # CLI helpers (run_evaluation.py)
├── tests/                    # Unit, integration, E2E (18 scenarios), MCP stdio, and evaluation tests
└── docs/                     # Architecture, mapping, API, testing, and user guides
```

## Key Architectural Patterns

### 1. Multi-Provider LLM Factory (`backend/core/llm_factory.py`)
- Registered providers: `"groq"` (primary), `"huggingface"` (optional remote endpoint), and `"ollama"` (optional local/remote server).
- Use `LLMFactory.invoke_with_fallback(...)` for free-text calls and `LLMFactory.invoke_structured_with_fallback(...)` (cascading `json_schema` -> `function_calling` -> `raw_json_validate`) for strict Pydantic extraction across `orbit_default_model` (`openai/gpt-oss-120b`), `orbit_fallback_model` (`openai/gpt-oss-20b`), and `orbit_secondary_fallback_model` (`qwen/qwen3.8-27b`).
- Notice `ModelFallbackMiddleware` excludes `qwen/qwen3.8-27b` from Groq tool-calling loops (`allow_qwen_tools=False`) to prevent XML parser incompatibility, while keeping it enabled for plain/raw-JSON generation.

### 2. Adding a New Specialist Agent
1. Subclass `BaseSpecialistAgent` in `backend/agents/`.
2. Define `name`, `purpose`, `system_instructions`, and implement `build_tools(user_id, tracker)`.
3. Wire into `backend/api/dependencies.py::get_specialist_agents()` and `OrbitMultiAgentWorkflow._agents` + `_build_graph()` in `backend/graphs/main_graph.py`.
4. Add the new agent name to `AgentName` in `backend/schemas/planning.py` and the supervisor prompt in `backend/agents/supervisor.py`.

### 3. Adding a New MCP Server or Tool
1. Implement `@mcp.tool()` handlers in `mcp_servers/<name>_server.py` using `mcp.server.mcpserver.MCPServer` with lightweight top-level imports so stdio handshakes complete rapidly (<1s).
2. Register `MCPServerSpec` with explicit `allowed_tools` and `mutating_tools` inside `ORBITMCPClient.create_default(...)` in `backend/services/mcp_client.py`.
3. Never expose shell execution or arbitrary filesystem paths; `ORBITMCPClient` blocks traversal sequences, null bytes, and unapproved mutations.

### 4. Security & Isolation Invariants
- Every user-scoped resource (Chroma vectors, tasks, email drafts, approvals, threads, long-term memories) filters strictly by `user_id`.
- External web/document text is treated strictly as untrusted data inside delimited blocks (`<retrieved_documents>`, `<untrusted_webpage>`).
- `backend/core/logging.py::SecretRedactingFilter` masks credentials in console logs and the UI log ring buffer.
- `frontend/` must remain 100% isolated from `backend/` imports (enforced by AST tests in `tests/test_ui_and_api.py`).
