# ORBIT AI — System Architecture

## 1. High-Level Layered Architecture

ORBIT separates presentation, API gateway, intelligence/classification, multi-agent orchestration, specialist capabilities, persistence, and external tool protocols into distinct layers:

```text
+-------------------------------------------------------------------+
|                        USER INTERFACE LAYER                       |
|            Streamlit App (frontend/streamlit_app.py)              |
|            [Future: WhatsApp / Additional Channels]               |
+---------------------------------+---------------------------------+
                                  | HTTP / SSE Streaming
                                  v
+-------------------------------------------------------------------+
|                   FASTAPI APPLICATION GATEWAY                     |
|      Routers (/chat, /documents, /tasks, /approvals, /health)     |
|      Request Validation · Auth/User Context · Middleware          |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                     CONVERSATION MANAGER                          |
|   Session/Thread Resolution · History Window · Summarization      |
|   Token Accounting & Cost Tracking · Long-Term Memory Injection   |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|               INTELLIGENT INPUT PROCESSING LAYER                  |
|  Sentiment Classifier (HF/NLI)  |  Intent & Topic Classifier      |
|  Entity Extractor               |  Structured Task Planner        |
|                     [Validated Pydantic Plan]                     |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                    LANGGRAPH ORCHESTRATOR                         |
|                    ORBIT Supervisor Node                          |
|   Routes via State + AgentResult · Parallel/Sequential Dispatch   |
|   Max Step Guardrails · Error Recovery · Approval Checkpoints     |
+--------+----------------+-----------------+-----------------+-----+
         |                |                 |                 |
         v                v                 v                 v
+--------------+  +--------------+  +--------------+  +-------------+
|  Knowledge   |  |   Research   |  |    Action    |  |   Content   |
|    Agent     |  |    Agent     |  |    Agent     |  |    Agent    |
+------+-------+  +------+-------+  +------+-------+  +------+------+
       |                 |                 |                 |
       v                 v                 v                 v
+--------------+  +--------------+  +--------------+  +-------------+
|   ChromaDB   |  | Tavily / Web |  | Tasks/Email  |  | Writer ->   |
|  all-MiniLM  |  | Search Tools |  | (Approval    |  | Reviewer -> |
|   (RAG)      |  |              |  |  Gated)      |  | Revision    |
+------+-------+  +------+-------+  +------+-------+  +-------------+
       |                 |                 |
       +--------+--------+--------+--------+
                |                 |
                v                 v
      [MCP Tool Servers]    [Shared Persistence & Telemetry]
      - knowledge_server    - PostgreSQL (Checkpointer + Store + App DB)
      - research_server     - Structured Logging & Token/Cost Ledger
      - task_server         - Human Approval Queue
```

## 2. Core Data & Control Flows

### 2.1 Request Lifecycle
1. **Ingress**: User submits a prompt (with `user_id` and `thread_id`) via Streamlit -> FastAPI `/chat` endpoint.
2. **Context Preparation**: Conversation Manager loads short-term thread state from LangGraph Checkpointer (`PostgresSaver` in production, `InMemorySaver` in dev/tests), retrieves relevant user-scoped long-term memories, and applies sliding-window / summarization policies if token thresholds are approached.
3. **Classification & Planning**:
   - **Sentiment Classifier** evaluates user tone (`positive`, `negative`, `neutral`, urgency) independently of intent.
   - **Intent & Topic Classifier** identifies primary intent (`chat`, `knowledge_rag`, `web_research`, `task_action`, `content_creation`, `memory_recall`, `multi_step`) using NLI zero-shot classification + LLM fallback for low-confidence cases.
   - **Structured Task Planner** generates a Pydantic-validated `TaskPlan` containing `objective`, `subtasks`, `required_agents`, `entities`, and `requires_approval`.
4. **Supervisor Orchestration (LangGraph)**:
   - The Supervisor inspects `TaskPlan`, `agent_results`, `iteration_count`, and `pending_approvals`.
   - Conditional edges dispatch one or more specialist agents (`knowledge_agent`, `research_agent`, `action_agent`, `content_agent`).
   - Each agent returns a uniform `AgentResult` contract (`agent_name`, `status`, `summary`, `findings`, `sources`, `requires_approval`, `next_action`).
5. **Approval Checkpoint**:
   - If an `ActionAgent` operation has external side effects (e.g., creating/sending emails, external bookings), execution pauses via LangGraph interrupt / approval state until the user explicitly approves or rejects via `/approvals`.
6. **Aggregation & Response**:
   - Supervisor verifies all subtasks are complete (or step budget reached), synthesizes the final grounded response with citations, updates token/cost records, and streams the answer back to the UI.

## 3. Agent Contracts & Responsibilities

| Component | Responsibility | Tools / Backing Store | Output Contract |
|---|---|---|---|
| **ORBIT Supervisor** | Task decomposition, dynamic routing, retry/fallback coordination, final synthesis | Shared `OrbitState`, LLM router | Final response + trace |
| **Knowledge Agent** | PDF/text ingestion, chunking, semantic search, grounded Q&A with `[Source N, Page X]` | `pypdf`, `all-MiniLM-L6-v2`, `ChromaDB`, MCP `knowledge_server` | `AgentResult` with doc/page citations |
| **Research Agent** | Multi-query search, page extraction, cross-source comparison, fact synthesis | `TavilySearch`, MCP `research_server` | `AgentResult` with URLs & comparison |
| **Action Agent** | Structured task CRUD, reminders, email drafting, approval-gated execution | PostgreSQL `tasks` table, MCP `task_server` | `AgentResult` (`requires_approval=True` for side effects) |
| **Content Agent** | Autonomous technical writing via Writer -> Reviewer (score/feedback) -> Revision subgraph | `ContentGraph` (`StateGraph`), Knowledge/Research outputs | `AgentResult` with final draft, score, revision log |

## 4. Shared Inter-Agent Communication Schema

All specialist agents return a standardized Pydantic `AgentResult` instead of unstructured text blobs:

```python
class AgentResult(BaseModel):
    agent_name: str
    status: Literal["completed", "needs_clarification", "awaiting_approval", "failed"]
    summary: str
    findings: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    requires_approval: bool = False
    next_action: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
```

## 5. Memory Architecture (Short-Term vs. Long-Term)

| Dimension | Short-Term Memory | Long-Term Memory |
|---|---|---|
| **Scope** | Single conversation thread (`user_id:thread_id`) | Cross-thread per user (`user_id`) |
| **Mechanism** | LangGraph Checkpointer (`PostgresSaver` / `InMemorySaver`) | LangGraph `PostgresStore` + PostgreSQL semantic/fact records |
| **Contents** | Turn messages, active `TaskPlan`, intermediate `AgentResult`s, tool calls, rolling summary | User preferences, ongoing projects, key decisions, recurring tasks |
| **Lifecycle** | Trimmed/summarized via `SummarizationMiddleware` when exceeding token thresholds | Explicitly extracted & curated (filtered; ephemeral chit-chat is excluded) |
| **Isolation** | Namespaced `thread_id` tied to authenticated `user_id` | Strictly partitioned by `user_id` on every read/write |

## 6. Security & Prompt-Injection Boundaries

1. **Untrusted Data Isolation**: Text retrieved from uploaded PDFs (`ChromaDB`) or web pages (`Tavily`) is wrapped in explicit data delimiters (e.g., `<retrieved_document>...</retrieved_document>`) inside `HumanMessage` / tool outputs — **never** interpolated directly into trusted `SystemMessage` instructions (fixing the vulnerability in `legacy_course_code/rag.py`).
2. **Human Approval Gate**: Any state-changing external tool (sending emails, modifying external calendars, external API mutations) is blocked by default (`requires_approval=True`) until explicitly approved.
3. **Execution Guardrails**: Maximum graph recursion/iteration depth, per-request token budgets, per-tool rate/call limits, and strict Pydantic schema validation on all tool inputs and outputs.
4. **Credential Hygiene**: All API keys and DB DSNs are loaded via `Pydantic Settings` from `.env` and redacted from logs.
