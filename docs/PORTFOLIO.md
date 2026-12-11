# ORBIT AI — Technical Project Portfolio

**Autonomous Multi-Agent Personal Knowledge & Workflow Assistant**  
*A working demonstration of LLM engineering, Retrieval-Augmented Generation, and agentic orchestration applied to a real, end-to-end product.*

> **Repository:** https://github.com/Shaik12316133/ORBIT-AI-Autonomous-Multi-Agent-Personal-Knowledge-and-Workflow-Assistant  
> *Prepared as a technical portfolio for AI / HR-Technology product engineering roles — mapping demonstrated engineering capability to the future of AI-powered HR systems.*

### How to Read This Portfolio
Every claim in this document is labeled by status:
- **`IMPLEMENTED`** — exists in the ORBIT AI codebase today.
- **`TRANSFERABLE`** — an underlying engineering capability that generalizes beyond the current personal-assistant use case.
- **`PROPOSED`** — a conceptual future architecture or HR product direction that has **not** been built.

---

## 1. Project Overview & Product Capabilities

### Problem Statement
Knowledge workers interact with information scattered across personal documents, the open web, task lists, and third-party productivity tools, switching context constantly between them. ORBIT AI was built to explore a single question with real engineering: *can one coherent, agent-based system unify document knowledge, live research, content creation, and task execution behind a single natural-language interface — while remaining transparent, controllable, and safe to act on a user's behalf?*

### Solution (`IMPLEMENTED`)
ORBIT AI is a modular, production-oriented autonomous multi-agent assistant. A LangGraph supervisor interprets each user request and routes it to one of four specialist agents — **Knowledge**, **Research**, **Action**, or **Content** — each backed by its own tools, retrieval pipeline, and external integrations. Persistent memory, conversation history, execution telemetry, and document vectors are stored in **PostgreSQL / Neon (`pgvector`)** and **ChromaDB**, and any action that reaches outside the system (sending an email, writing to a calendar, opening a GitHub issue, creating a Notion page) is gated behind an explicit **human-approval checkpoint**.

### Main Functionality (`IMPLEMENTED`)
- Natural-language chat interface over personal knowledge and tasks.
- Multi-document upload and search across PDF, TXT, and Markdown sources.
- Hybrid retrieval (dense vector + BM25 keyword + RRF + Cross-Encoder reranking + MMR) over uploaded knowledge.
- Live web research with source extraction via Tavily.
- Structured content generation with review, scoring, and iterative revision.
- Natural-language task creation with relative-date resolution.
- Approval-gated actions across Gmail, Google Calendar, Google Drive, GitHub, and Notion.
- Persistent long-term memory, thread checkpoints, and telemetry across sessions/restarts.

### Technology Stack (`IMPLEMENTED`)
`Python 3.14` · `FastAPI` · `Pydantic` · `LangChain` · `LangGraph` · `Groq` · `Hugging Face Transformers` · `Sentence Transformers` · `Ollama` · `ChromaDB` · `PostgreSQL (Neon pgvector)` · `Tavily` · `MCP` · `Streamlit`

---

## 2. System Architecture (`IMPLEMENTED`)

```mermaid
flowchart LR
    User["User (Natural language)"] --> UI["Streamlit (Frontend UI)"]
    UI --> API["FastAPI (Backend / REST API)"]
    API --> Sup["Supervisor (LangGraph orchestration)"]
    Sup --> Agents["Specialist Agents"]
    Sup --> Tools["Tools / RAG / LLMs"]
    Sup --> DB["PostgreSQL (Neon pgvector) / ChromaDB"]
```

- **Frontend — Streamlit (`frontend/streamlit_app.py`, `app.py`):** Decoupled presentation layer providing chat, multi-document upload, Thinking Effort routing, connector management, usage telemetry, and inline Approve/Cancel controls over FastAPI REST calls.
- **Backend — FastAPI (`backend/main.py`, `backend/api/`):** Modular REST API built on Pydantic models separating routing, orchestration, retrieval, connectors, and persistence.
- **Orchestration — LangGraph Supervisor (`backend/agents/supervisor.py`, `backend/graphs/main_graph.py`):** Interprets intent, plans tasks, supports sequential and parallel `Send` delegation, enforces step guardrails, and pauses at `interrupt()` approval checkpoints before external writes.
- **Persistence — PostgreSQL (Neon `pgvector`) & ChromaDB (`backend/database/`, `backend/memory/`, `backend/rag/`):** PostgreSQL stores LangGraph thread checkpoints, conversation titles, long-term semantic memory, execution/token telemetry, external connector state, and `384`-dim document chunks/embeddings (`pgvector` in cloud/Neon mode, `ChromaDB` in isolated local mode).

---

## 3. Agentic AI, Hybrid RAG & MCP Engineering (`IMPLEMENTED`)

### Four Specialist Agents
| Agent | Responsibilities |
|---|---|
| **Knowledge Agent** | Document search and retrieval, multi-document knowledge management, full-document content review. |
| **Research Agent** | Live web search via Tavily, SSRF-safe webpage content extraction, source citation. |
| **Action Agent** | Task creation and management, relative date resolution, approval-based drafts, external connector integration. |
| **Content Agent** | Structured content generation, research-to-writing workflow, editorial scoring, and iterative revision. |

### Multi-Agent Execution Flow
```mermaid
flowchart LR
    Req["User Request"] --> Intent["Intent Classification & Task Plan"]
    Intent --> Sup["Supervisor"]
    Sup --> KA["Knowledge Agent"]
    Sup --> RA["Research Agent"]
    Sup --> AA["Action Agent"]
    Sup --> CA["Content Agent"]
    KA --> Tools["Tool Execution"]
    RA --> Tools
    AA --> Tools
    CA --> Tools
    Tools --> Gate["Human Approval (when required)"]
    Gate --> Resp["Validated Response"]
```

### Hybrid RAG Pipeline
```mermaid
flowchart LR
    Up["Doc Upload (PDF/TXT/MD)"] --> Parse["Parsing"]
    Parse --> Chunk["Tokenizer-Aligned Chunking"]
    Chunk --> Emb["all-MiniLM-L6-v2 Embeddings"]
    Emb --> Search["Neon pgvector / ChromaDB + BM25"]
    Search --> RRF["Reciprocal Rank Fusion"]
    RRF --> Rerank["Cross-Encoder Rerank + MMR"]
    Rerank --> Gen["Context Assembly -> LLM Response"]
```

### MCP Integration (`mcp_servers/`)
ORBIT AI implements four Model Context Protocol servers — **Knowledge**, **Research**, **Task**, and **Connectors** — exposing standardized, JSON-Schema-validated tools with permission allowlists and mutation approval enforcement across Gmail, Google Calendar, Google Drive, GitHub, and Notion.

---

## 4. AI Automation, Reliability & Testing Evidence (`IMPLEMENTED`)

- **LLM Provider & Cost Routing:** Groq primary inference (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) + Hugging Face & Ollama adapters, query-type token budgets, Thinking Effort routing (`Auto`, `Fast`, `Balanced`, `Deep`), retries, and sliding-window summarization.
- **Human Approval & Guardrails:** Every external write (sending Gmail, creating Calendar events, opening GitHub issues, creating Notion pages) queues for explicit human confirmation with a cancellation path; secret-redacted logging and Pydantic boundary validation protect all endpoints.
- **Testing Evidence:** The repository includes 26 test modules and a 35-case evaluation harness (`scripts/run_evaluation.py`). Recorded verification runs captured in project history:
  - Run 1 (Core, APIs, Tools, MCP, Persistence, Supervisor, UI — non-live): `48 passed, 7 deselected`
  - Run 2 (RAG Chunking, Hybrid Retrieval, Evaluator, 35-Case Suite): `7 passed, 1 deselected`
  - Run 3 (Classifiers, Live Chat, Templates, Live Approval Workflow): `7 passed`
  - Run 4 (Middleware, Summarization, UI AppTest, Live Knowledge & Action Agents): `13 passed`
  - Run 5 (Connectors, MCP, Supervisor, Middleware, UI — non-live): `17 passed, 2 deselected`
  - Run 6 (Streamlit UI & Embedded `app.py` Boot Checks): `4 passed`
  - Run 7 (Live Neon `pgvector` Rebuild Persistence, Knowledge API, MCP, UI): `14 passed, 1 deselected`

---

## 5. How ORBIT AI Architecture Applies to HR Technology

> **Critical distinction:** ORBIT AI is a personal knowledge and workflow assistant. It does **not** contain an ATS, LMS, employee management system, recruitment platform, or HR analytics product. Below maps **`IMPLEMENTED`** engineering capabilities onto **`PROPOSED`** HR problem domains as architectural directions.

| HR Domain | Existing Capability (`IMPLEMENTED`) | Potential HR Application (`PROPOSED`) |
|---|---|---|
| **A. Recruitment & Candidate Intelligence** | NLP sentiment/intent classification, structured extraction, specialist agent routing | Candidate profile understanding, job-description matching, recruitment workflow automation, candidate information extraction |
| **B. Learning Intelligence** | Document ingestion, semantic retrieval, hybrid RAG, contextual Q&A, content generation | Personalized learning assistants, employee knowledge discovery, learning-content generation, skill-development support |
| **C. People Intelligence** | Structured data extraction, classification, LLM reasoning, PostgreSQL persistence, telemetry | Competency information extraction, workforce knowledge analysis, organizational insight generation |
| **D. Employee Experience** | Conversational interface, persistent memory, RAG, external integrations, task management | Employee self-service assistant, HR policy copilot, leave-policy assistant, internal knowledge discovery |
| **E. Autonomous HR Workflows** | Multi-agent orchestration, MCP tool integration, connectors, human approval checkpoints | Onboarding coordination, employee query routing, HR document workflows, interview scheduling assistance, approval-gated HR automation |

---

## 6. Proposed HR AI Product Vision (`PROPOSED` — Not Implemented)

The conceptual architecture below illustrates how ORBIT AI’s implemented patterns (supervisor orchestration, hybrid RAG, MCP boundaries, and human-approval checkpoints) generalize to HR-specific products. None of these HR agents are built in this repository.

```mermaid
flowchart LR
    HUI["HR User Interface (PROPOSED)"] --> Copilot["HR Copilot (PROPOSED)"]
    Copilot --> Orch["Agent Orchestrator (PROPOSED)"]
    Orch --> R["Recruitment Agent (PROPOSED)"]
    Orch --> L["Learning Agent (PROPOSED)"]
    Orch --> E["Employee Experience Agent (PROPOSED)"]
    Orch --> P["People Intelligence Agent (PROPOSED)"]
    R --> Sources["HR Data Sources (PROPOSED)"]
    L --> Sources
    E --> Sources
    P --> Sources
    Sources --> Exec["Governed Workflow Execution (PROPOSED)"]
```

- **Illustrative Workflow 1 — HR Policy Question (`PROPOSED`):** Employee asks an HR policy question -> orchestrator routes to knowledge-retrieval agent -> hybrid RRF + Cross-Encoder search over policy corpus -> grounded cited answer.
- **Illustrative Workflow 2 — Onboarding Coordination (`PROPOSED`):** New-hire onboarding request -> coordinated document prep, account provisioning requests, and calendar scheduling -> human-approval checkpoint before external execution.

---

## 7. Technical Competency Matrix & Engineering Approach (`IMPLEMENTED`)

| Competency | Demonstrated Through ORBIT AI |
|---|---|
| **Python Development** | Modular backend, agents, retrieval, and orchestration (Python 3.14) |
| **Backend Engineering & APIs** | FastAPI REST service with Pydantic schemas and clean dependency injection |
| **LLM Integration & Orchestration** | Multi-provider adapters (Groq, Hugging Face, Ollama) with effort routing and fallbacks |
| **Agentic AI & Multi-Agent Systems** | Four specialist agents coordinated by a LangGraph supervisor with conditional & parallel routing |
| **Retrieval-Augmented Generation** | Hybrid dense + BM25 retrieval, RRF fusion, Cross-Encoder reranking, and MMR diversification |
| **Vector Databases & Semantic Search** | Neon `pgvector` + ChromaDB dual backend with Sentence Transformer embeddings and fast tokenizer chunking |
| **PostgreSQL & Persistent Memory** | Thread checkpoints, long-term semantic memory, usage telemetry, connectors, and document vectors |
| **MCP & Tool Integration** | Four custom MCP servers (`Knowledge`, `Research`, `Task`, `Connectors`) exposing schema-validated tools |
| **Workflow Automation** | Natural-language task planning, relative dates, and approval-gated multi-step workflows |
| **Human-in-the-Loop Architecture** | Explicit Approve / Cancel checkpoints gating every external write action |
| **Model Routing & Token Optimization** | Query-type token budgets, Thinking Effort controls, and cost/latency telemetry |
| **Testing, Debugging & Evaluation** | 26 test modules, unit/integration/UI tests, and a 35-case evaluation harness |
| **Full-Stack Delivery** | Decoupled Streamlit UI + FastAPI backend + Neon PostgreSQL persistence + cloud deployment |

### Engineering Mindset: From Ambiguous Problem to Working Product
1. Identify a real-world problem worth solving.
2. Translate ambiguous requirements into concrete functional modules.
3. Design a modular, extensible architecture before writing feature code.
4. Select appropriate LLMs and open-weight models for the task.
5. Build APIs and integrate the databases the product needs.
6. Implement agent orchestration and retrieval pipelines.
7. Integrate external tools and third-party services.
8. Add validation, permissions, and human-approval checkpoints.
9. Test individual components and full end-to-end workflows.
10. Iterate deliberately toward a more reliable product.
