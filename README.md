# ORBIT AI — Autonomous Multi-Agent Personal Knowledge & Workflow Assistant

**ORBIT AI** is a modular, production-oriented multi-agent AI system built with **FastAPI**, **LangGraph**, **LangChain**, **Groq**, **Hugging Face**, **ChromaDB**, **PostgreSQL**, **Model Context Protocol (MCP)**, and **Streamlit**.

Originally transformed from standalone AI engineering course scripts (preserved under `legacy_course_code/`), ORBIT cleanly separates API gateway routes, intelligent input classification/planning, hybrid RAG document intelligence, tool-using specialist agents, supervisor orchestration, dual-layer persistence, configurable reliability middleware, autonomous article writing/revision, MCP servers/clients, and a decoupled Streamlit UI.

---

## Core Capabilities

1. **Intelligent Conversational Assistant**: Streaming SSE and multi-turn sessions with `tiktoken`-based token accounting, cost estimation, sliding window trimming, and rolling summarization (`backend/services/conversation_manager.py`).
2. **Input Classification & Task Planning**: Dedicated Hugging Face NLI sentiment polarity (`SentimentClassifier`), zero-shot intent & topic classification (`IntentAndTopicClassifier`) with Groq LLM fallback, and Pydantic-validated `TaskPlan` extraction (`StructuredTaskPlanner`).
3. **Hybrid RAG Document Intelligence**: PDF/TXT/MD ingestion (`pypdf`), Hugging Face Fast Tokenizer chunking (`all-MiniLM-L6-v2` aligned), dense ChromaDB + BM25 RRF + `ms-marco-MiniLM-L-6-v2` CrossEncoder reranking + MMR diversity, strict `user_id` isolation, and untrusted-context XML fencing (`backend/rag/`).
4. **Specialist Tool-Using Agents**: `KnowledgeAgent`, `ResearchAgent` (Tavily + SSRF-safe page extraction), `ActionAgent` (tasks, relative dates, approval-gated email drafts), and `ContentAgent` returning uniform `AgentResult` schemas (`backend/agents/`).
5. **LangGraph Multi-Agent Orchestrator**: Dynamic `SupervisorAgent` supporting sequential and parallel `Send` delegation, `interrupt()` human approval checkpoints (`Command(resume=...)`), error recovery, and `ArticleWritingWorkflow` (`Research -> Writer -> Reviewer -> Revision`) (`backend/graphs/`).
6. **Dual-Layer Persistence & Memory**: LangGraph `PostgresSaver` / `InMemorySaver` thread checkpoints paired with a separate semantic `LongTermMemoryManager` in PostgreSQL (`backend/database/postgres.py`, `backend/memory/`).
7. **Middleware & Reliability Engine**: Validation, safety/prompt-injection checks, token budgets, execution timeouts, retries, model fallbacks, summarization, and telemetry (`backend/middleware/`).
8. **Model Context Protocol (MCP)**: Official `mcp>=2.0.0` stdio/in-process `MCPServer`s (`mcp_servers/knowledge_server.py`, `research_server.py`, `task_server.py`) connected via permission-checked, JSON-Schema-validated `ORBITMCPClient`.
9. **Streamlit Command Center**: Thin presentation workspace (`frontend/streamlit_app.py`) communicating strictly over HTTP/SSE (`frontend/api_client.py`).

---

## Quick Start

### 1. Environment Setup
Copy `.env.example` to `.env` and fill in your keys (`GROQ_API_KEY`, `TAVILY_API_KEY`, `DATABASE_URL`, optional `HF_TOKEN`). Never commit `.env`.

### 2. Single-Command Local Launch or Streamlit Cloud Deployment
Deploy directly on Streamlit Community Cloud using **Main file path:** `app.py` (with `GROQ_API_KEY`, optional `TAVILY_API_KEY`, `HF_TOKEN`, and cloud `DATABASE_URL` in Streamlit Secrets; falls back cleanly to in-memory state if `DATABASE_URL` is omitted), or run locally in one command:
```powershell
C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe -m streamlit run app.py
```

### 3. Split Backend + Frontend Local Run (Optional)
Run FastAPI directly (`http://127.0.0.1:8000/docs`):
```powershell
C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe -m uvicorn backend.main:app --reload
```

And Streamlit separately:
```powershell
C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe -m streamlit run frontend/streamlit_app.py
```

### 4. Run Tests & Evaluation Benchmark
```powershell
# Phase 12 evaluation benchmark (35 cases)
C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe scripts/run_evaluation.py

# Test suites
C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe -m pytest tests/test_evaluation.py tests/test_integration_e2e.py -v
```

---

## Documentation
- [Final Architecture](docs/FINAL_ARCHITECTURE.md)
- [User Guide](docs/USER_GUIDE.md)
- [Developer Guide](docs/DEVELOPER_GUIDE.md)
- [API Reference](docs/API_REFERENCE.md)
- [Testing & Evaluation Guide](docs/TESTING_GUIDE.md)
- [Course Code Mapping](docs/COURSE_CODE_MAPPING.md)
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md)
