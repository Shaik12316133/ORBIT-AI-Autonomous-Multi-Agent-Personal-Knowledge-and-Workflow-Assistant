# ORBIT AI — FastAPI Reference

All endpoints are served by `backend/main.py` (`uvicorn backend.main:app --reload`), with OpenAPI docs available at `/docs`.

## 1. Health & Core Chat
- `GET /health` — Application status and active LLM provider readiness.
- `POST /api/v1/chat` — Single-turn completion via configured LLM provider & `SystemRole`.
- `GET /api/v1/chat/roles` — List built-in system behavioral roles.
- `GET /api/v1/chat/providers` — List registered `LLMFactory` providers (`groq`, `huggingface`, `ollama`).
- `GET /api/v1/chat/providers/readiness` — Provider configuration readiness (secrets masked).

## 2. Stateful Conversations & Streaming
- `POST /api/v1/conversations` — Create a user-scoped conversation session.
- `GET /api/v1/conversations?user_id=...` — List user sessions.
- `GET /api/v1/conversations/{session_id}?user_id=...` — Inspect session messages, summary, and token/cost usage.
- `DELETE /api/v1/conversations/{session_id}?user_id=...` — Delete a user-owned session.
- `POST /api/v1/conversations/{session_id}/messages` — Run a synchronous session turn.
- `POST /api/v1/conversations/{session_id}/stream` — Stream live Server-Sent Events (`meta`, `delta`, `done`).
- `POST /api/v1/conversations/{session_id}/summarize?user_id=...` — Trigger rolling summarization.

## 3. Classification & Task Planning
- `POST /api/v1/planning/sentiment` — Dedicated sentiment polarity & urgency classification.
- `POST /api/v1/planning/classify` — Zero-shot intent & domain topic classification (`NLI` + LLM fallback).
- `POST /api/v1/planning/analyze` — Combined sentiment, intent, entity extraction, and `TaskPlan` synthesis.

## 4. Knowledge Base & Hybrid RAG
- `POST /api/v1/knowledge/ingest/text` — Index raw text/markdown for `user_id`.
- `POST /api/v1/knowledge/ingest/file` — Upload PDF, TXT, or Markdown multipart file for `user_id`.
- `GET /api/v1/knowledge/documents?user_id=...` — List uploaded documents owned by `user_id`.
- `DELETE /api/v1/knowledge/documents/{doc_id}?user_id=...` — Remove document and its Chroma chunks.
- `POST /api/v1/knowledge/search` — Hybrid dense + BM25 RRF + CrossEncoder + MMR search.
- `POST /api/v1/knowledge/query` — Grounded Q&A returning page-level citations and explicit abstention when evidence is missing.

## 5. Specialist Agents, Tasks & Approvals
- `GET /api/v1/agents` — List registered specialist agents and their tools.
- `POST /api/v1/agents/{agent_name}/run` — Invoke `knowledge_agent`, `research_agent`, `action_agent`, or `content_agent` directly.
- `GET /api/v1/agents/actions/state?user_id=...` — Inspect tasks, email drafts, and approval items.
- `POST /api/v1/agents/actions/tasks` — Create a user-scoped task directly.
- `PATCH /api/v1/agents/actions/tasks/{task_id}` — Update user-owned task status.
- `POST /api/v1/agents/actions/approvals/{approval_id}/resolve` — Approve or reject a pending external action/email draft.

## 6. Multi-Agent & Article Workflows
- `POST /api/v1/workflows/run` — Execute `OrbitMultiAgentWorkflow` (memory load, classify/plan, supervisor sequential/parallel delegation, interrupt checkpoints).
- `POST /api/v1/workflows/resume` — Resume a paused approval checkpoint (`approved=true/false`).
- `GET /api/v1/workflows/{session_id}/state?user_id=...` — Inspect persisted workflow state & interrupts.
- `GET /api/v1/workflows/history?user_id=...` — List saved workflow/research runs.
- `POST /api/v1/workflows/article` — Execute `ArticleWritingWorkflow` (`Research -> Writer -> Reviewer -> Revision`).
- `GET /api/v1/workflows/articles?user_id=...` — List generated articles and revision histories.
- `POST /api/v1/orbit/run`, `GET /api/v1/orbit/state/{session_id}`, `GET /api/v1/orbit/memory` — Legacy MVP orchestrator endpoints preserved for compatibility.

## 7. Memory & Persistence
- `GET /api/v1/memory/threads?user_id=...` — List user-owned persisted threads.
- `POST /api/v1/memory/threads/{session_id}/switch?user_id=...` — Switch active user thread.
- `GET /api/v1/memory/threads/{session_id}/messages?user_id=...` — Read persisted checkpoint messages & summary.
- `POST /api/v1/memory/threads/{session_id}/summarize?user_id=...` — Summarize persisted thread history.
- `DELETE /api/v1/memory/threads/{session_id}?user_id=...` — Delete thread and checkpoints.
- `POST /api/v1/memory/items`, `GET /api/v1/memory/items?user_id=...`, `POST /api/v1/memory/items/search`, `PATCH /api/v1/memory/items/{memory_id}`, `DELETE /api/v1/memory/items/{memory_id}?user_id=...` — Long-term memory CRUD & MiniLM semantic retrieval.

## 8. Model Context Protocol (MCP)
- `GET /api/v1/mcp/servers` — List registered `knowledge`, `research`, and `task` MCP servers.
- `GET /api/v1/mcp/tools?server_name=...&refresh=false` — Discover allowed MCP tool schemas.
- `POST /api/v1/mcp/call` — Execute an MCP tool with permission checks and JSON Schema validation.

## 9. Telemetry, Logs & Settings
- `GET /api/v1/metrics/summary?user_id=...` — Aggregated executions, tokens, estimated USD cost, latency, and fallbacks.
- `GET /api/v1/metrics/executions?user_id=...&agent_name=...&limit=50` — Per-agent telemetry history.
- `GET /api/v1/metrics/middleware/config` — Active `MiddlewareConfig`.
- `GET /api/v1/metrics/logs?limit=100&level=...` — Secret-redacted application log buffer.
- `GET /api/v1/metrics/runtime-config`, `PATCH /api/v1/metrics/runtime-config` — Inspect and safely update non-secret runtime parameters.
