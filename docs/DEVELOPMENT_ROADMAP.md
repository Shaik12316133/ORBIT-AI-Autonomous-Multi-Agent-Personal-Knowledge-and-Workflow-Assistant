# ORBIT AI — Development Roadmap

Each phase follows the strict 8-step lifecycle: **Inspect -> Explain -> Plan -> Implement -> Test -> Document -> Report -> Stop (wait for approval)**.

---

## Phase 0 — Codebase Audit & Architecture Design *(Current Phase)*
- **Objective**: Inspect all legacy scripts, installed packages, and system services; design target architecture and phase plan.
- **Key Deliverables**:
  - `docs/PROJECT_OVERVIEW.md`
  - `docs/SYSTEM_ARCHITECTURE.md`
  - `docs/COURSE_CODE_MAPPING.md`
  - `docs/DEVELOPMENT_ROADMAP.md`
  - `docs/TECH_STACK.md`
  - `docs/ARCHITECTURAL_DECISIONS.md`
- **Exit Criteria**: User reviews and approves architecture and Phase 1 plan.

## Phase 1 — Project Foundation & Core LLM Engine *(Completed)*
- **Objective**: Establish production package layout, configuration, logging, FastAPI healthcheck, and a clean Groq LLM + prompt engine.
- **Reuse**: `chat_bot.py` (Groq client setup), `prompt_template.py` (fixed variable validation), `chat_prompt_template.py` (`ChatPromptTemplate` + LCEL), `pydantic_validation.py`.
- **Implemented Files**:
  - `pyproject.toml`, `.env.example`, `.gitignore`, `backend/` layout
  - `backend/core/config.py` (Pydantic Settings), `backend/core/logging.py` (secret redaction), `backend/core/exceptions.py`, `backend/core/llm_factory.py` (provider registry for `groq`)
  - `backend/prompts/roles.py`, `backend/prompts/templates.py`
  - `backend/schemas/chat.py`, `backend/services/chat_service.py`
  - `backend/main.py`, `backend/api/dependencies.py`, `backend/api/routes/health.py`, `backend/api/routes/chat.py`
  - Tests: `tests/test_config.py`, `tests/test_logging.py`, `tests/test_prompts.py`, `tests/test_llm_factory.py`, `tests/test_chat_service.py`, `tests/test_api.py` (17/17 passing against live Groq).

## Phase 2 — Conversation Management & Token Engine *(Completed)*
- **Objective**: Add stateful conversation loops, SSE/async streaming, accurate token counting, cost estimation, sliding window, and summarization.
- **Reuse**: `chat_bot.py` (`trim_messages`, `summarize_messages`, `tiktoken`), `summarization_middleware.py`.
- **Implemented Files**:
  - `backend/core/token_tracker.py` (model-aware `o200k_harmony`/`o200k_base`/`cl100k_base` counting, context-window validation, configurable USD cost ledger)
  - `backend/schemas/conversation.py`, `backend/services/conversation_manager.py` (user-isolated `SessionStore`, streaming `stream_turn`, sliding window, rolling summarization separating `active_messages` from `archived_messages`, CLI loop helper)
  - `backend/api/routes/conversations.py` (session CRUD, `/messages`, `/stream` SSE, `/summarize`)
  - Tests: `tests/test_token_tracker.py`, `tests/test_conversation_manager.py`, `tests/test_conversations_api.py`.

## Phase 3 — Intelligent Classification & Task Planning *(Completed)*
- **Objective**: Classify sentiment, intent, and topic cleanly before routing; produce Pydantic-validated `TaskPlan`s.
- **Reuse**: `sentiment_analysis.py`, `structured_output.py`, `pydantic_validation.py`.
- **Implemented Files**:
  - `backend/classifiers/hf_pipelines.py` (lazy CPU singleton loader for HF pipelines)
  - `backend/classifiers/sentiment.py` (dedicated sentiment & urgency classifier + Groq fallback)
  - `backend/classifiers/intent.py` (NLI `distilbert-base-uncased-mnli` intent & topic classifier + confidence/margin hybrid LLM fallback)
  - `backend/classifiers/task_planner.py` (`with_structured_output` + safety approval guardrails -> `TaskPlan`)
  - `backend/schemas/planning.py`, `backend/services/input_processor.py`, `backend/api/routes/planning.py`
  - Tests: `tests/test_classifiers.py`, `tests/test_planning_api.py`.

## Phase 3.5 — MVP Orchestrator, Large/Fallback Models & Universal State Memory *(Completed)*
- **Objective**: Connect Phase 1–3 components into a runnable end-to-end LangGraph MVP with a high-parameter default LLM (`openai/gpt-oss-120b`), small-model fallback (`openai/gpt-oss-20b`), structured JSON pipelines, and thread + cross-thread state memory before Phase 4 (RAG).
- **Implemented Files**:
  - `backend/core/llm_factory.py` (`create_resilient_chat_model`, `invoke_with_fallback`, `invoke_structured_with_fallback`)
  - `backend/memory/state_memory.py` (`UniversalStateMemory`, `UserMemoryProfile`, `InMemorySaver` checkpointer + `InMemoryStore` cross-thread memory with selective fact extraction)
  - `backend/graphs/mvp_state.py`, `backend/graphs/mvp_orchestrator.py` (`OrbitMVPOrchestrator` routing across `conversational_pipeline`, `research_pipeline`, `action_pipeline`, and `content_pipeline` with structured JSON outputs)
  - `backend/schemas/orchestrator.py`, `backend/api/routes/orbit.py` (`/api/v1/orbit/run`, `/state/{session_id}`, `/memory`)
  - Tests: `tests/test_mvp_orchestrator.py`, `tests/test_llm_factory.py`.

## Phase 4 — Embeddings & RAG Knowledge Engine *(Completed)*
- **Objective**: Production document ingestion, chunking, vector indexing, retrieval evaluation, and grounded cited answers.
- **Reuse**: `embedding.py`, `rag.py`.
- **Implemented Files**:
  - `backend/rag/ingestion.py` (PDF via `pypdf` + TXT/MD extraction, text preprocessing, deterministic `doc_id`)
  - `backend/rag/chunking.py` (fast Rust HuggingFace `BertTokenizerFast` aligned to `all-MiniLM-L6-v2`, configurable overlap, collision-free `doc_id:page:idx:hash` IDs)
  - `backend/rag/embeddings.py` (lazy singleton `all-MiniLM-L6-v2` on CPU + cosine search)
  - `backend/rag/vectorstore.py` (ChromaDB persistence, `user_id` isolation, upsert/replace, deletion)
  - `backend/rag/hybrid.py` & `backend/rag/reranker.py` (Hybrid Dense + BM25 RRF fusion, CPU `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking, and MMR diversity)
  - `backend/rag/retrieval.py` (`RAGService` with untrusted `<retrieved_documents>` isolation, grounded `[Source N]` citations, abstention)
  - `backend/rag/evaluator.py` (multi-config chunk size/overlap Hit@K & MRR benchmark)
  - `backend/schemas/rag.py`, `backend/api/routes/knowledge.py`, plus `knowledge_pipeline` wired in `OrbitMVPOrchestrator`
  - Tests: `tests/test_rag.py`, `tests/test_rag_evaluation.py`, `tests/test_knowledge_api.py`.

## Phase 5 — Specialized Tool-Using Agents *(Completed)*
- **Objective**: Build independently testable specialist agents with uniform `AgentResult` contracts and validated tools.
- **Reuse**: `agent.py`, `structured_output.py`, `pydantic_validation.py`.
- **Implemented Files**:
  - `backend/tools/base.py` (`build_validated_tool`, `ToolExecutionTracker`, retries, argument validation, secret redaction)
  - `backend/tools/knowledge_tools.py`, `research_tools.py` (`TavilySearch` + SSRF-safe `fetch_webpage_text`), `action_tools.py` (`ActionStore`, task CRUD, approval-gated `draft_email`), `content_tools.py`, `utility_tools.py` (AST math & date resolver)
  - `backend/agents/base.py` (`BaseSpecialistAgent` wrapping `create_agent` with `120B`->`20B` fallback & structured `AgentResult`), `knowledge_agent.py`, `research_agent.py`, `action_agent.py`, `content_agent.py`
  - `backend/schemas/agents.py`, `backend/api/routes/agents.py`
  - Tests: `tests/test_tools.py`, `tests/test_agents.py`.

## Phase 6 — LangGraph Supervisor & Multi-Agent Orchestration *(Completed)*
- **Objective**: Connect classification, planning, specialist agents, conditional edges, and approval checkpoints in LangGraph.
- **Reuse**: `langGraph.py`, `conditional_edges.py`, `agent.py`.
- **Implemented Files**:
  - `backend/graphs/state.py` (`OrbitSupervisorState` with `add_messages` and turn-resetting parallel-safe `turn_list_reducer`)
  - `backend/agents/supervisor.py` (`SupervisorAgent` with dynamic state-driven delegation, max-step guardrails, approval enforcement, and fallback routing)
  - `backend/graphs/main_graph.py` (`OrbitMultiAgentWorkflow`: sequential & parallel `Send` dispatch, `interrupt()` approval checkpoints with `Command(resume=...)`, `error_recovery`, `result_validation`, memory persistence)
  - `backend/schemas/workflow.py`, `backend/api/routes/workflows.py` (`/api/v1/workflows/run`, `/resume`, `/{session_id}/state`)
  - Tests: `tests/test_supervisor_workflow.py`.

## Phase 7 — Memory & Checkpoint Persistence *(Completed)*
- **Objective**: Implement dual-layer memory: thread-scoped short-term checkpoints and user-isolated long-term memory in PostgreSQL.
- **Reuse**: `checkpointers.py`, `summarization_middleware.py`.
- **Implemented Files**:
  - `backend/database/postgres.py` (`PostgresDatabaseManager` with `psycopg_pool.ConnectionPool` and `orbit_threads` / `orbit_long_term_memories` tables)
  - `backend/memory/checkpointer.py` (`CheckpointerFactory` for `InMemorySaver`/`PostgresSaver` + `InMemoryStore`/`PostgresStore` + `SummarizationMiddleware`)
  - `backend/memory/thread_manager.py` (`ThreadManager`: thread listing, ownership-checked switching, checkpoint message retrieval, summarization, deletion)
  - `backend/memory/long_term_store.py` (`LongTermMemoryManager`: separate durable user memory, selective retention, MiniLM semantic retrieval, deduplication, update/delete)
  - `backend/memory/state_memory.py`, `backend/schemas/memory.py`, `backend/api/routes/memory.py`
  - Tests: `tests/test_persistence_memory.py`.

## Phase 8 — Middleware & Reliability Engine *(Completed)*
- **Objective**: Enforce execution limits, retries, timeouts, token budgets, model fallbacks, and safety checks uniformly.
- **Reuse**: `summarization_middleware.py`.
- **Implemented Files**:
  - `backend/middleware/validation.py` (`RequestValidationMiddleware`), `budgets.py` (`TokenBudgetMiddleware`), `timeouts.py` (`ExecutionTimeoutMiddleware`), `retry.py` (`RetryPolicyMiddleware`), `safety.py` (`SafetyApprovalMiddleware`), `summarization.py` (`SummarizationMiddlewareAdapter`), `model_fallback.py` (`ModelFallbackMiddleware`), `telemetry.py` (`ExecutionTelemetryStore`), `pipeline.py` (`MiddlewarePipeline`)
  - `backend/tools/base.py` (`ToolExecutionTracker(max_calls=...)`), `backend/agents/base.py`, `backend/graphs/main_graph.py`
  - `backend/schemas/middleware.py`, `backend/api/routes/metrics.py` (`/api/v1/metrics/executions`, `/summary`, `/middleware/config`)
  - Tests: `tests/test_middleware.py`.

## Phase 9 — Article Writing & Revision Workflow *(Completed)*
- **Objective**: Complete the autonomous Research -> Writer -> Reviewer -> Revision subgraph.
- **Reuse**: `Automated_article_writing & Revision_system.py`, `prompt_template.py`, `chat_prompt_template.py`, `conditional_edges.py`.
- **Implemented Files**:
  - `backend/graphs/content_graph.py` (`ContentState` fixing `revesion_count` -> `revision_count`, `ArticleWritingWorkflow` with Tavily research node, writer node, rubric-scored reviewer node with deterministic structural enforcement, bounded conditional revision loop, source preservation, and revision history tracking)
  - `backend/schemas/content.py` (`ContentReviewResult`, `RevisionHistoryEntry`, `ArticleWorkflowRequest`, `ArticleWorkflowResponse`)
  - `backend/prompts/templates.py` (`article_writer`, `article_reviewer`, `article_revision`)
  - `backend/agents/content_agent.py` (`run_article_workflow`), `backend/api/routes/workflows.py` (`POST /api/v1/workflows/article`)
  - Tests: `tests/test_content_workflow.py`.

## Phase 10 — Model Context Protocol (MCP) Integration *(Completed)*
- **Objective**: Expose Knowledge, Research, and Task capabilities via standardized MCP servers and connect agents via an MCP client layer.
- **Implemented Files**:
  - `mcp_servers/knowledge_server.py` (`search_documents`, `retrieve_document`, `get_document_metadata` — user-isolated read-only RAG)
  - `mcp_servers/research_server.py` (`search_web`, `extract_page_content`, `compare_sources` — Tavily + SSRF-safe public HTTP extraction)
  - `mcp_servers/task_server.py` (`create_task`, `update_task`, `list_tasks`, `complete_task` — user-isolated task store with optional JSON persistence)
  - `backend/services/mcp_client.py` (`ORBITMCPClient` using official `mcp>=2.3.0` `Client` + `StdioServerParameters` supporting both `stdio` subprocess and `in_process` transports, JSON Schema validation via `jsonschema`, path-traversal/dangerous-tool blocks, mutation approval gates, and LangChain `StructuredTool` adaptation)
  - `backend/schemas/mcp.py`, `backend/core/exceptions.py`, `backend/api/routes/mcp.py` (`/api/v1/mcp/servers`, `/tools`, `/call`), plus optional `mcp_client` wiring on `KnowledgeAgent`, `ResearchAgent`, and `ActionAgent`
  - Tests: `tests/test_mcp.py` (3/3 passing including real stdio subprocess discovery/calls, security & validation rejections, and `ActionAgent` MCP execution).

## Phase 11 — Final Application Interface *(Completed)*
- **Objective**: Build a polished Streamlit workspace backed strictly by FastAPI APIs.
- **Reuse**: Concepts from `app.py` (replaced by thin API client).
- **Implemented Files**:
  - `frontend/api_client.py` (`OrbitAPIClient`: pure HTTP/SSE client with zero `backend` imports), `frontend/streamlit_app.py` (6-workspace UI covering all 15 features: Chat + streaming, History Sidebar, New Conversations, Upload & KB Management, Agent Execution Status, Task Dashboard, Research Reports, Generated Articles, Memory & MCP Inspector, Token Usage, Cost Dashboard, Redacted Logs, Human Approval Queue, and Settings)
  - Backend parity routes in `backend/api/routes/agents.py` (task & approval actions), `backend/api/routes/workflows.py` (`/history`, `/articles`), `backend/api/routes/metrics.py` (`/logs`, `/runtime-config`), `backend/core/logging.py`, `backend/services/workspace_store.py`
  - Tests: `tests/test_ui_and_api.py`.

## Phase 12 — Integration Testing & Final Hardening *(Completed)*
- **Objective**: Validate all 18 end-to-end scenarios, run the 35-prompt evaluation benchmark, and finalize production docs.
- **Implemented Files**:
  - `backend/evaluation/dataset.py`, `runner.py`, `scripts/run_evaluation.py` (35 labeled evaluation requests measuring all 10 metrics: intent accuracy, retrieval relevance, faithfulness, routing accuracy, completion rate, tool success, latency, tokens, cost, error rate)
  - `tests/test_evaluation.py`, `tests/test_integration_e2e.py` (verifying all 18 integration scenarios end-to-end)
  - `README.md`, `docs/USER_GUIDE.md`, `docs/DEVELOPER_GUIDE.md`, `docs/API_REFERENCE.md`, `docs/TESTING_GUIDE.md`, `docs/FINAL_ARCHITECTURE.md`.
