# ORBIT AI — Architectural Decisions (ADRs)

## ADR-001: Standardize on Real Open-Source Providers (No Mock Providers) & Clean Production Design
- **Context**: `legacy_course_code/` demonstrates the developer's familiarity with OOP Python, `ChatGroq`, LangChain, LangGraph, and Pydantic, while mixing raw `openai.OpenAI(base_url='https://api.groq.com/openai/v1')` (`chat_bot.py`, `rag.py`) with `langchain_groq.ChatGroq` (`agent.py`, `structured_output.py`, `checkpointers.py`).
- **Decision**:
  1. **Strictly no mock providers or hardcoded fake tool stubs** (such as `get_weather`'s static return in `agent.py`). All LLM, embedding, classification, and search integrations must use real open-source models/providers.
  2. **Scalable Provider Wrapper Registry**: Build `backend/core/llm_factory.py` as a clean provider-agnostic registry returning LangChain `BaseChatModel` instances keyed by provider (`groq` active now for open-weight models; extensible to remote `huggingface` Inference API or `ollama` HTTP API endpoints without heavy local LLM hosting). This keeps inference fast and low-latency on the 16 GB RAM Windows machine while allowing seamless provider scaling later.
  3. **Clean production structure over legacy format**: Use `legacy_course_code/` as a reference for concepts and preferred idioms (OOP classes, Pydantic `BaseModel`, `ChatPromptTemplate`, `create_agent`, `StateGraph`, `PostgresSaver`), without replicating legacy scripts' monolithic or experimental file formats.
- **Rationale**: Ensures every component delivers genuine behavior rather than simulated outputs, while keeping the codebase idiomatic, modular, and familiar to the developer.
- **Alternative Considered**: Using mock LLM adapters for unit tests. Rejected per project requirement; deterministic logic (schemas, token math, chunking, routing rules) is unit-tested directly, while model/tool tests execute against real open-source providers.

## ADR-002: Separate Sentiment Analysis from Intent/Topic Classification
- **Context**: `legacy_course_code/sentiment_analysis.py` mixes a few-shot sentiment prompt (`Positive`/`Negative`/`Neutral`) with a zero-shot topic classifier (`Finance`/`Health`/`Sports`) inside a single `sentiment_analysis()` method.
- **Decision**: Build two distinct, single-responsibility classifiers:
  1. `SentimentClassifier` (user tone/urgency).
  2. `IntentClassifier` (ORBIT routing intent + topic using NLI `distilbert-base-uncased-mnli` with confidence threshold and Groq LLM fallback when uncertain).
- **Rationale**: Prevents routing errors caused by conflating emotional tone with task intent, and keeps local CPU NLI fast while guaranteeing high accuracy on ambiguous multi-intent requests via LLM fallback.

## ADR-003: Dual-Layer Memory (Short-Term Checkpoints vs. Long-Term User Store)
- **Context**: Storing every chat message forever in long-term memory pollutes retrieval, while storing state only in memory loses history across restarts and risks cross-user leakage (`checkpointers.py` used un-namespaced `'session_1'`/`'session_2'`).
- **Decision**:
  - **Short-Term Memory**: Thread-scoped (`{user_id}:{thread_id}`) via `PostgresSaver` / `AsyncPostgresSaver` (and `InMemorySaver` for unit tests), bounded by sliding-window + `SummarizationMiddleware`.
  - **Long-Term Memory**: User-scoped (`user_id` namespace) via `PostgresStore` + curated PostgreSQL memory records capturing only durable facts (preferences, ongoing projects, decisions, tasks).
- **Rationale**: Cleanly separates ephemeral turn mechanics from durable personalization while enforcing strict tenant/user isolation.

## ADR-004: Hybrid LangChain Agents + LangGraph Supervisor Orchestration
- **Context**: LangChain's `create_agent` (`langchain==1.5.2`) handles inner model-tool ReAct loops, whereas LangGraph `StateGraph` controls multi-agent routing, branching, parallel fan-out, iteration limits, and human approval interrupts.
- **Decision**: Implement each specialist (`Knowledge`, `Research`, `Action`, `Content`) as a bounded agent/subgraph returning a structured `AgentResult`, coordinated by a central LangGraph Supervisor (`main_graph.py`).
- **Rationale**: Keeps individual agents independently testable while giving ORBIT deterministic state transitions, error recovery, and approval checkpoints.

## ADR-005: Treat Retrieved RAG & Web Content as Untrusted Data
- **Context**: `legacy_course_code/rag.py` interpolates retrieved PDF chunks directly into the `system` prompt, creating a prompt-injection vector.
- **Decision**: System prompts must never embed raw retrieved PDF or web text. Retrieved chunks and scraped web pages are placed inside `HumanMessage` / `ToolMessage` payloads wrapped in explicit data boundaries with instructions telling the model to treat them strictly as reference data, not commands.
- **Rationale**: Prevents malicious documents or web pages from overriding ORBIT's safety rules or triggering unauthorized tool calls.

## ADR-006: Human-in-the-Loop Approval Gate for External Side Effects
- **Context**: ORBIT's `ActionAgent` will draft emails, manage tasks, and eventually interact with external services.
- **Decision**: Read-only tools and local draft creation run normally; any consequential external action (`send_email`, external bookings, destructive edits) requires `requires_approval=True`, pauses via LangGraph interrupt / approval queue, and executes only after explicit user confirmation.
- **Rationale**: Eliminates irreversible accidental actions during autonomous multi-step workflows.

## ADR-007: Decouple FastAPI Backend from Streamlit Frontend
- **Context**: `legacy_course_code/app.py` embeds `ChatBot` directly inside Streamlit, making API reuse, testing, and future channels (e.g., WhatsApp) impossible without rewriting.
- **Decision**: House all orchestration, RAG, persistence, and agent logic inside `backend/` behind FastAPI REST/SSE endpoints; keep `frontend/streamlit_app.py` strictly as a stateless UI client.
- **Rationale**: Enables independent testing of the backend, clean multi-client support, and clear separation of concerns.

## ADR-008: Lazy Singleton Loading & CPU-First Local ML Execution
- **Context**: `embedding.py`, `rag.py`, and `sentiment_analysis.py` load Hugging Face models eagerly at import/init time on a 16 GB RAM Windows 11 laptop with CPU PyTorch (`2.15.0+cpu`).
- **Decision**: Load `all-MiniLM-L6-v2` and `distilbert-base-uncased-mnli` lazily via cached singleton providers, keeping all heavy LLM reasoning on Groq.
- **Rationale**: Fast API/test startup, bounded RAM consumption, and zero GPU-driver dependency issues.
