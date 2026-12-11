# ORBIT AI — Project Overview

## 1. Vision & Identity

**ORBIT** (*Autonomous Multi-Agent Personal Knowledge and Workflow Assistant*) is a modular, production-oriented AI engineering platform built by consolidating and upgrading standalone course experiments from `legacy_course_code/` into a cohesive multi-agent system.

Rather than acting as a single-turn stateless chatbot, ORBIT understands natural-language instructions, classifies user intent and sentiment, builds validated structured plans, delegates work to specialized tool-using agents via LangGraph, retrieves grounded knowledge from documents via ChromaDB, searches the live web via Tavily, enforces human approval gates before consequential actions, and maintains both short-term session checkpoints and long-term cross-session memory in PostgreSQL.

## 2. Core Capabilities

1. **Intelligent Conversational Assistant**: Stateful, streaming conversations with token accounting, cost estimation, sliding-window trimming, and automatic summarization.
2. **Knowledge & Document Intelligence (RAG)**: PDF and text ingestion, configurable chunking, stable chunk IDs, `all-MiniLM-L6-v2` embeddings, ChromaDB vector search, and grounded answers with page-level citations.
3. **Autonomous Web Research**: Multi-query Tavily web search, source extraction, cross-source comparison, and structured referenced reports.
4. **Structured Task Planning & Action Execution**: Intent/sentiment classification, Pydantic-validated task schemas, task CRUD, email drafting, and explicit human-in-the-loop approval gates for sensitive actions.
5. **Autonomous Content Creation**: Research-backed Writer -> Reviewer (scoring + feedback) -> Revision loop with bounded iteration limits.
6. **Long-Term Personalized Memory**: Thread-scoped short-term state (`PostgresSaver`) separated from user-scoped cross-thread long-term memory (`PostgresStore` / PostgreSQL tables) with strict user isolation.
7. **Standardized Tool Interoperability (MCP)**: Dedicated MCP servers for Knowledge, Research, and Task domains with argument validation and permission boundaries.

## 3. Workspace Audit Summary

An audit of `D:\Collage Files\Projects\ORBIT` on 2026-12-10 found:
- **`legacy_course_code/`**: 16 Python files (15 course scripts + 1 VS Code `tempCodeRunnerFile.py` fragment), 1 sample PDF (`symptoms.pdf`), 1 persisted Chroma store (`chroma/`), `Pipfile`/`Pipfile.lock`, `.vscode/settings.json`, and `.env` (defining `GROQ_API_KEY`, `HF_TOKEN`, `TAVILY_API_KEY`, `DATABASE_URL`).
- **Python Environment**: Python `3.14.7` in Pipenv virtualenv `AI_Engineering-o_SsKqzP` with LangChain `1.5.2`, LangGraph `1.2.25`, `langchain-groq` `1.2.1`, `chromadb` `1.5.9`, `transformers` `5.26.0`, `sentence-transformers` `6.3.0`, `torch` `2.15.0+cpu`, `langgraph-checkpoint-postgres` `3.2.1`, `streamlit` `1.67.0`, and `uvicorn` `0.55.0`.
- **Database Service**: Local `postgresql-x64-19` Windows service is installed and running.
- **Missing Target Packages**: `fastapi`, `mcp`, and `pytest` are not yet installed in the virtualenv and will be added in their respective phases.

## 4. Target Project Structure

```text
ORBIT-AI/
├── legacy_course_code/       # Preserved untouched as original learning reference
├── backend/
│   ├── api/                  # FastAPI routers (chat, documents, tasks, approvals, metrics)
│   ├── core/                 # Settings (Pydantic Settings), logging, exceptions, LLM factory, token/cost engine
│   ├── agents/               # Supervisor + Knowledge, Research, Action, Content agents
│   ├── graphs/               # Main supervisor graph & article writing/revision graph
│   ├── classifiers/          # Sentiment (NLI/HF), intent, topic classifiers & fallback logic
│   ├── prompts/              # Versioned PromptTemplate & ChatPromptTemplate registry
│   ├── schemas/              # Pydantic models (TaskPlan, AgentResult, ChatDTO, ApprovalRequest)
│   ├── tools/                # Common tool interface, Tavily search, document & task tools
│   ├── rag/                  # Ingestion, chunking, embeddings, ChromaDB vectorstore, retriever
│   ├── memory/               # Short-term checkpointer, long-term user store, summarization
│   ├── middleware/           # Validation, retry, timeouts, token budgets, approval & model fallback
│   ├── services/             # Application orchestration services (chat, RAG, MCP client)
│   ├── database/             # PostgreSQL connection pool & relational models (tasks, logs, approvals)
│   └── main.py               # FastAPI entrypoint
├── mcp_servers/
│   ├── knowledge_server.py   # MCP Knowledge tools (read-only)
│   ├── research_server.py    # MCP Research tools
│   └── task_server.py        # MCP Task tools (with approval checks)
├── frontend/
│   └── streamlit_app.py      # Thin Streamlit client calling FastAPI backend
├── data/
│   ├── documents/            # Uploaded source documents
│   └── chroma/               # Production ChromaDB persistence directory
├── tests/                    # Unit, integration, and evaluation test suite
├── docs/                     # Architecture, mapping, roadmap, and user/developer guides
├── scripts/                  # Setup, ingestion, and evaluation helper scripts
├── .env.example              # Safe template of required environment variables
├── .gitignore
├── pyproject.toml
├── README.md
└── docker-compose.yml        # Optional containerized Postgres / service setup
```

## 5. Development Rules & Guardrails

- **Phase-by-phase delivery**: Only one phase is designed, implemented, tested, and documented at a time; progression waits for explicit user approval (`"Proceed to Phase N"`).
- **Preserve legacy code**: `legacy_course_code/` remains intact as a reference archive.
- **Cost & resource efficiency (Windows 11, 16 GB RAM, AMD GPU)**: Remote open-weight inference via Groq (`openai/gpt-oss-20b` and configurable open-source models) plus optional local open-source providers (Ollama / Hugging Face `transformers`); CPU-only PyTorch (`2.15.0+cpu`) for `all-MiniLM-L6-v2` and `distilbert-base-uncased-mnli` with lazy singleton loading; strictly **no mock or hardcoded fake providers** anywhere—tests run against real local open-source providers/components or live configured open-source endpoints with explicit integration markers.
- **Security**: Never commit `.env` or log secrets; isolate memory by `user_id` + `thread_id`; treat retrieved RAG chunks and web pages as untrusted data (strictly separated from system instructions); enforce human approval before external side effects.
