# ORBIT AI — Autonomous Multi-Agent Personal Knowledge & Workflow Assistant

**ORBIT AI** is a modular, production-oriented multi-agent AI system built with **FastAPI**, **LangGraph**, **LangChain**, **Groq**, **Hugging Face**, **ChromaDB**, **PostgreSQL (Neon `pgvector`)**, **Model Context Protocol (MCP)**, and **Streamlit**.

> **Technical Portfolio:** See [`docs/PORTFOLIO.md`](docs/PORTFOLIO.md) for the full 8-section engineering portfolio — covering Problem Statement, Architecture Diagrams, Specialist Agents, Hybrid RAG, Reliability & Approval Controls, Testing Evidence, Competency Matrix, and how ORBIT AI's implemented engineering patterns map conceptually (`PROPOSED`) to next-generation HR-Technology systems.

Originally transformed from standalone AI engineering course scripts (preserved under `legacy_course_code/`), ORBIT cleanly separates API gateway routes, intelligent input classification/planning, hybrid RAG document intelligence, tool-using specialist agents, supervisor orchestration, dual-layer persistence, configurable reliability middleware, autonomous article writing/revision, MCP servers/clients, external service Connectors, and a unified ChatGPT-style Streamlit UI.

---

## Interface Preview

### Unified ChatGPT-Style Assistant & Thinking Effort Selector
![ORBIT Chat Interface](docs/assets/orbit-chat-ui.png)

### Persistent Profile, Model Quotas & Token Telemetry
![ORBIT Profile & API Usage](docs/assets/orbit-profile-usage.png)

### Connected Apps & Services (Gmail, Calendar, Drive, GitHub, Notion)
![ORBIT Connected Apps & Services](docs/assets/orbit-connectors.jpg)

---

## Core Capabilities (`IMPLEMENTED`)

1. **Dynamic Effort & Query-Type Cost Routing (`backend/core/model_router.py`)**:
   - ChatGPT-style **Thinking Effort** selector (`Auto`, `Fast`, `Balanced`, `Deep`) plus per-query-type token, iteration, and retrieval budgets across `chat`, `memory_recall`, `task_action`, `knowledge_rag`, `web_research`, `content_creation`, and `multi_step`.
   - Routes routine queries to fast/economical models (`openai/gpt-oss-20b`) and escalates complex analyses, multi-step workflows, and long technical writing to `openai/gpt-oss-120b`, with automatic fallback.
2. **Intelligent Conversational Assistant (`backend/services/conversation_manager.py`)**: Streaming SSE and multi-turn sessions with `tiktoken`-based token accounting, cost estimation, sliding window trimming, and rolling summarization.
3. **Input Classification & Task Planning (`backend/classifiers/`)**: Dedicated Hugging Face NLI sentiment polarity (`SentimentClassifier`), zero-shot intent & topic classification (`IntentAndTopicClassifier`) with fast greeting shortcuts and Groq LLM fallback, and Pydantic-validated `TaskPlan` extraction (`StructuredTaskPlanner`).
4. **Hybrid RAG Document Intelligence (`backend/rag/`)**: Multi-document PDF/TXT/MD ingestion (`pypdf`), fast Hugging Face tokenizer chunking (`all-MiniLM-L6-v2` aligned), **Neon `pgvector` + ChromaDB** dual vector storage paired with BM25 RRF + `ms-marco-MiniLM-L-6-v2` CrossEncoder reranking + MMR diversity, strict `user_id` isolation, and untrusted-context XML fencing.
5. **Specialist Tool-Using Agents (`backend/agents/`)**: `KnowledgeAgent`, `ResearchAgent` (Tavily + SSRF-safe page extraction), `ActionAgent` (tasks, relative dates, approval-gated drafts & connector actions), and `ContentAgent` returning uniform `AgentResult` schemas.
6. **LangGraph Multi-Agent Orchestrator (`backend/graphs/`)**: Dynamic `SupervisorAgent` supporting sequential and parallel `Send` delegation, `interrupt()` human approval checkpoints (`Command(resume=...)`), humanized NLP error recovery, and `ArticleWritingWorkflow` (`Research -> Writer -> Reviewer -> Revision`).
7. **Dual-Layer Persistence & Telemetry (`backend/database/`, `backend/memory/`, `backend/middleware/`)**: PostgreSQL / Neon persistence for LangGraph thread checkpoints (`PostgresSaver`), long-term semantic user memories (`PostgresStore` + `orbit_long_term_memories`), intent-derived chat thread titles (`orbit_threads`), execution/token usage metrics (`orbit_execution_metrics`), external connector configs (`orbit_connectors`), and document vectors (`orbit_documents`, `orbit_document_chunks`).
8. **Model Context Protocol (MCP) & External Connectors (`mcp_servers/`, `backend/connectors/`)**:
   - Four official `mcp>=2.0.0` stdio/in-process `MCPServer`s (`knowledge_server.py`, `research_server.py`, `task_server.py`, `connectors_server.py`) accessed via permission-checked, JSON-Schema-validated `ORBITMCPClient`.
   - Built-in ChatGPT-style **Connectors** for **Gmail** (IMAP/SMTP App Password or OAuth), **Google Calendar**, **Google Drive**, **GitHub**, and **Notion** with masked credentials, live connection verification, On/Off toggles, and mandatory human approval before external writes.
9. **Unified Streamlit UI (`app.py`, `frontend/streamlit_app.py`)**: Thin presentation workspace communicating strictly over HTTP/SSE (`frontend/api_client.py`) with zero `backend.*` imports, paired with a root `app.py` entrypoint for one-command local launch or direct Streamlit Cloud deployment.

---

## Quick Start

### 1. Environment Setup
Copy `.env.example` to `.env` and fill in your keys (`GROQ_API_KEY`, `TAVILY_API_KEY`, `DATABASE_URL`, optional `HF_TOKEN`). Never commit `.env`.

### 2. Deploy on Render (Recommended — Full Backend + Frontend)
This repo includes [`render.yaml`](render.yaml), [`Dockerfile`](Dockerfile), and [`scripts/start_render.py`](scripts/start_render.py) to run FastAPI (`127.0.0.1:8000`) and Streamlit (`0.0.0.0:$PORT`) together cleanly:
- **Option A — Render Blueprint:** Create a **New → Blueprint** on Render pointing to this GitHub repository (`render.yaml` auto-configures CPU-only PyTorch, `Python 3.12.8`, and `/_stcore/health`).
- **Option B — Manual Render Web Service:**
  - **Build Command:** `pip install --upgrade pip && pip install --extra-index-url https://download.pytorch.org/whl/cpu torch && pip install -r requirements.txt`
  - **Start Command:** `python scripts/start_render.py`
  - **Health Check Path:** `/_stcore/health`
- Add `GROQ_API_KEY`, optional `TAVILY_API_KEY`, `HF_TOKEN`, and cloud `DATABASE_URL` (e.g., Neon PostgreSQL with `pgvector`) in Render **Environment Variables** (falls back to in-memory persistence if `DATABASE_URL` is omitted).

### 3. Single-Command Local Launch or Streamlit Cloud Deployment
Deploy directly on Streamlit Community Cloud using **Main file path:** `app.py` (using [requirements.txt](requirements.txt) and your Neon `DATABASE_URL` in Secrets), or run locally in one command:
```powershell
C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe -m streamlit run app.py
```

### 4. Split Backend + Frontend Local Run (Optional)
Run FastAPI directly (`http://127.0.0.1:8000/docs`):
```powershell
C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe -m uvicorn backend.main:app --reload
```

And Streamlit separately:
```powershell
C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe -m streamlit run frontend/streamlit_app.py
```

### 5. Run Tests & Evaluation Benchmark
```powershell
# Phase 12 evaluation benchmark (35 cases)
C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe scripts/run_evaluation.py

# Test suites
C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe -m pytest tests/test_connectors.py tests/test_mcp.py tests/test_ui_and_api.py tests/test_middleware.py -v
```

---

## Documentation
- **[Technical Project Portfolio](docs/PORTFOLIO.md)** — Engineering showcase, architecture diagrams, testing evidence, competency matrix & HR-Tech vision (`PROPOSED`)
- [Final Architecture](docs/FINAL_ARCHITECTURE.md)
- [User Guide](docs/USER_GUIDE.md)
- [Developer Guide](docs/DEVELOPER_GUIDE.md)
- [API Reference](docs/API_REFERENCE.md)
- [Testing & Evaluation Guide](docs/TESTING_GUIDE.md)
- [Course Code Mapping](docs/COURSE_CODE_MAPPING.md)
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md)
