# ORBIT AI — Course Code Mapping & Audit

This document audits every file found in `legacy_course_code/` and maps reusable concepts, classes, prompts, and patterns into ORBIT's production modules while documenting bugs and limitations identified during Phase 0 inspection.

> **Preservation & Style Policy**: Original files under `legacy_course_code/` are preserved untouched as a reference for the course concepts and Python/LangChain/LangGraph/Pydantic styles you are comfortable with. Production modules under `backend/`, `mcp_servers/`, `frontend/`, and `tests/` adopt clean, modern software architecture rather than copying legacy script layouts verbatim, and strictly avoid mock providers or hardcoded stubs.

---

## Summary Matrix

| Legacy File | Course Concepts | Disposition | Target ORBIT Module(s) | Target Phase |
|---|---|---|---|---|
| `chat_bot.py` | Groq OpenAI-compat client, streaming, `tiktoken`, sliding window, summarization, token cap | Integrated & upgraded (Phases 1 & 2 Done) | `backend/core/llm_factory.py`, `backend/core/token_tracker.py`, `backend/services/chat_service.py`, `backend/services/conversation_manager.py` (`tests/test_token_tracker.py`, `tests/test_conversation_manager.py`, `tests/test_conversations_api.py`) | Phases 1 & 2 (Done) |
| `app.py` | Streamlit conversational UI & `session_state` | Replaced with decoupled thin API client | `frontend/api_client.py`, `frontend/streamlit_app.py` (`tests/test_ui_and_api.py`) | Phase 11 (Done) |
| `prompt_template.py` | `PromptTemplate` variable formatting | Integrated & fixed | `backend/prompts/templates.py` (`tests/test_prompts.py`) | Phase 1 (Done) |
| `chat_prompt_template.py` | `ChatPromptTemplate`, `MessagesPlaceholder`, LCEL `prompt \| llm` | Integrated | `backend/prompts/templates.py`, `backend/services/chat_service.py` (`tests/test_prompts.py`, `tests/test_chat_service.py`) | Phase 1 (Done) |
| `pydantic_validation.py` | Pydantic v2 `BaseModel`, `Field` constraints, coercion | Integrated across DTOs & planning schemas | `backend/schemas/chat.py`, `backend/schemas/conversation.py`, `backend/schemas/planning.py` (`tests/test_classifiers.py`, `tests/test_planning_api.py`) | Phases 1 & 3 (Done) |
| `structured_output.py` | `ChatGroq.with_structured_output(..., method='json_schema')` | Integrated & hardened with fallback | `backend/classifiers/task_planner.py`, `backend/classifiers/intent.py` (`tests/test_classifiers.py`) | Phase 3 (Done) |
| `sentiment_analysis.py` | HF `pipeline("zero-shot-classification")` (`distilbert-base-uncased-mnli`), few-shot sentiment prompt | Split, fixed & upgraded | `backend/classifiers/hf_pipelines.py`, `backend/classifiers/sentiment.py`, `backend/classifiers/intent.py` (`tests/test_classifiers.py`) | Phase 3 (Done) |
| `embedding.py` | `SentenceTransformer("all-MiniLM-L6-v2")`, cosine similarity, `util.semantic_search` | Integrated & lazy-loaded | `backend/rag/embeddings.py` (`tests/test_rag.py`) | Phase 4 (Done) |
| `rag.py` | `PdfReader`, `RecursiveCharacterTextSplitter`, MD5 chunk IDs, `Chroma`, `similarity_search_with_score`, grounded citations | Integrated, secured & upgraded to Hybrid + Reranker + HF Fast Tokenizer | `backend/rag/ingestion.py`, `chunking.py`, `vectorstore.py`, `hybrid.py`, `reranker.py`, `retrieval.py`, `evaluator.py`, `backend/api/routes/knowledge.py` (`tests/test_rag.py`, `tests/test_rag_evaluation.py`, `tests/test_knowledge_api.py`) | Phase 4 (Done) |
| `agent.py` | `langchain.agents.create_agent`, `ChatGroq`, `TavilySearch`, Python tool docstrings | Upgraded & replaced stub | `backend/agents/`, `backend/tools/` (`tests/test_tools.py`, `tests/test_agents.py`) | Phase 5 (Done) |
| `langGraph.py` | `StateGraph`, `TypedDict` state, `START`, node registration | Upgraded to multi-agent supervisor & MVP graphs | `backend/graphs/state.py`, `backend/graphs/main_graph.py`, `backend/graphs/mvp_orchestrator.py` (`tests/test_supervisor_workflow.py`, `tests/test_mvp_orchestrator.py`) | Phase 6 (Done) & Phase 9 |
| `conditional_edges.py` | `add_conditional_edges`, loop routing to `END` | Integrated with `Send` parallel fan-out & max-step bounds | `backend/graphs/main_graph.py`, `backend/agents/supervisor.py` (`tests/test_supervisor_workflow.py`) | Phase 6 (Done) & Phase 9 |
| `checkpointers.py` | `PostgresSaver.from_conn_string`, `setup()`, `thread_id`, `get_state()` | Fixed, user-scoped & upgraded | `backend/database/postgres.py`, `backend/memory/checkpointer.py`, `backend/memory/thread_manager.py` (`tests/test_persistence_memory.py`) | Phase 7 (Done) |
| `summarization_middleware.py` | `SummarizationMiddleware` with `create_agent` + `PostgresSaver` | Parameterized & integrated across memory & middleware | `backend/memory/checkpointer.py`, `backend/middleware/summarization.py`, `backend/middleware/pipeline.py` (`tests/test_persistence_memory.py`, `tests/test_middleware.py`) | Phases 7 & 8 (Done) |
| `Automated_article_writing & Revision_system.py` | `Content(TypedDict)` state schema | Completed & upgraded | `backend/graphs/content_graph.py`, `backend/schemas/content.py`, `backend/agents/content_agent.py`, `backend/prompts/templates.py`, `backend/api/routes/workflows.py` (`tests/test_content_workflow.py`) | Phase 9 (Done) |
| `tempCodeRunnerFile.py` | VS Code Code Runner snippet (`vectorstore.add_documents`) | Do not reuse (artifact) | N/A (leave in `legacy_course_code/`) | N/A |

---

## Detailed File-by-File Audit

### 1. `chat_bot.py` (238 lines)
- **Concepts Demonstrated**: OpenAI SDK pointed at Groq (`base_url='https://api.groq.com/openai/v1'`), streaming completions, `tiktoken` (`cl100k_base`) token counting, `trim_messages()` sliding window, `summarize_messages()`, session token cap (`10000`).
- **Key Symbols**: `ChatBot.__init__`, `trim_messages`, `summarize_messages`, `bot`, `chat`, `report`, `main`.
- **Bugs & Limitations Identified**:
  1. In `chat()`, `self.iteration` is incremented, but when `bot()` is called externally (e.g., by `app.py`), `self.iteration` stays `0`. Because `0 % 5 == 0`, `summarize_messages()` runs on **every** turn in Streamlit!
  2. When `len(other_messages) <= 10`, `early_messages` is empty or holds all messages while `last_messages` is `[]`, causing `summarize_messages()` to wipe out recent turns or summarize an empty list.
  3. Repeated calls to `summarize_messages()` append multiple `role='system'` summary messages rather than replacing/updating a single rolling summary.
  4. `time.sleep(0.05)` blocks the thread during streaming; `print()` side effects inside `bot()` couple core logic to stdout.
  5. `chat()` lowercases all user input (`strip().lower()`) and rejects prompts > 10 tokens.
  6. Model (`'openai/gpt-oss-20b'`) and system prompt (`'answer properly'`) are hardcoded.
- **Production Integration**: Extract LLM client creation into `backend/core/llm_factory.py`, token/cost math into `backend/core/token_tracker.py`, and non-blocking async/generator streaming + history trimming into `backend/services/chat_service.py` (Phases 1–2).

### 2. `app.py` (49 lines)
- **Concepts Demonstrated**: Streamlit `st.chat_message`, `st.chat_input`, `st.session_state` persistence.
- **Bugs & Limitations Identified**:
  1. Directly instantiates `ChatBot()` inside Streamlit, mixing UI and business logic.
  2. `bot()` prints streamed chunks to terminal stdout while `st.write(response)` waits until completion (no live UI streaming).
  3. Maintains duplicate message state in both `st.session_state.bot.messages` and `st.session_state.chat_history`.
- **Production Integration**: Replace in Phase 11 with `frontend/streamlit_app.py` communicating solely with FastAPI via HTTP/SSE.

### 3. `prompt_template.py` (38 lines)
- **Concepts Demonstrated**: `langchain_core.prompts.PromptTemplate` formatting.
- **Key Symbols**: `Agent.chat`.
- **Bugs & Limitations Identified**:
  1. Typo in `input_variables=['uesr_name', 'brand_name']` vs. `{user_name}` in template string and `prompt.format(user_name=...)`.
  2. `self.llm` (`ChatGroq`) is instantiated in `__init__` but never used.
- **Production Integration**: Fix variable naming and build a validated prompt registry in `backend/prompts/` (Phase 1).

### 4. `chat_prompt_template.py` (49 lines)
- **Concepts Demonstrated**: `ChatPromptTemplate.from_messages`, `MessagesPlaceholder`, LCEL composition (`prompt | self.llm`), typed `HumanMessage`/`AIMessage` history.
- **Reusable Logic**: Clean message template + LCEL chain invocation pattern.
- **Improvements Needed**: Parameterize system roles, externalize prompt definitions, add token/usage metadata capture.
- **Production Integration**: `backend/prompts/chat_prompts.py` and `backend/services/chat_service.py` (Phase 1).

### 5. `pydantic_validation.py` (17 lines)
- **Concepts Demonstrated**: Pydantic v2 `BaseModel`, `Field` validation rules (`min_length`, `max_length`, `ge`, `le`), automatic string-to-int coercion.
- **Reusable Logic**: Declarative schema validation pattern.
- **Production Integration**: Foundation for all DTOs, `TaskPlan`, `AgentResult`, and tool input schemas in `backend/schemas/` (Phases 1 & 3).

### 6. `structured_output.py` (48 lines)
- **Concepts Demonstrated**: `ChatGroq.with_structured_output(User, method='json_schema')` with low temperature (`0.1`).
- **Reusable Logic**: Native JSON-schema structured extraction pattern on Groq.
- **Improvements Needed**: Add retry/repair fallback when Groq returns invalid JSON or schema mismatch, and replace demo `User` schema with ORBIT's `TaskPlan` and `AgentResult` schemas.
- **Production Integration**: `backend/classifiers/task_planner.py` (Phase 3) and specialist agent wrappers (Phase 5).

### 7. `sentiment_analysis.py` (88 lines)
- **Concepts Demonstrated**: Hugging Face `transformers.pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")`, few-shot sentiment prompt template.
- **Bugs & Limitations Identified**:
  1. Imports unused `OpenAI` and defines unused `self.messages` (few-shot Positive/Negative/Neutral examples).
  2. Method `sentiment_analysis()` actually runs zero-shot topic classification over `['Finance', 'Health', 'Sports']`, conflating sentiment analysis with topic classification.
  3. Typo in attribute `self.classifer`.
  4. Eager model download/load inside `__init__`.
- **Production Integration**: Separate cleanly into `backend/classifiers/sentiment.py` (dedicated sentiment polarity/urgency) and `backend/classifiers/intent.py` (NLI zero-shot intent/topic classification with confidence thresholds and LLM fallback) using lazy singleton model loading on CPU (Phase 3).

### 8. `embedding.py` (88 lines)
- **Concepts Demonstrated**: `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")`, `util.cos_sim`, `util.semantic_search`.
- **Bugs & Limitations Identified**:
  1. Instantiates `SentenceTransformer` at module import time (blocks startup/imports).
  2. `find_closest()` re-encodes the entire corpus on every query.
- **Production Integration**: Wrap in a lazy-loaded, configurable embedding service in `backend/rag/embeddings.py` (Phase 4).

### 9. `rag.py` (149 lines)
- **Concepts Demonstrated**: `pypdf.PdfReader` page extraction with metadata, `RecursiveCharacterTextSplitter.from_tiktoken_encoder`, MD5 chunk IDs, `HuggingFaceEmbeddings` (`normalize_embeddings=True`), persistent `Chroma` (`hnsw:space='cosine'`), `similarity_search_with_score`, strict citation + abstention system prompt.
- **Bugs & Limitations Identified**:
  1. **Security Risk**: Retrieved `{context}` is interpolated directly into the `system` prompt, allowing malicious text inside a PDF to perform system-prompt injection.
  2. Re-ingests `symptoms.pdf` on every run of `main()`.
  3. MD5 of `page_content` alone can collide across different files/pages; IDs should incorporate `doc_id` + `page` + `chunk_index` + content hash.
  4. Hardcoded collection `'medical_data'`, relative `'./chroma'` directory, `'symptoms.pdf'`, medical prompt, and raw `OpenAI` client instead of `ChatGroq`.
  5. Lowercases queries (`strip().lower()`).
- **Production Integration**: Split into `backend/rag/ingestion.py`, `chunking.py`, `vectorstore.py`, and `retrieval.py`; support PDF + TXT/MD, document deletion/update, metadata filtering (`user_id`, `doc_id`), and untrusted-context XML/fence wrapping inside `HumanMessage` (Phase 4).

### 10. `agent.py` (61 lines)
- **Concepts Demonstrated**: LangChain 1.5.2 `create_agent(model=self.llm, tools=[...])`, `ChatGroq`, `TavilySearch(max_results=2)`, custom function tool with docstring schema.
- **Bugs & Limitations Identified**:
  1. Passes `SystemMessage` inside `self.messages` instead of `create_agent(..., system_prompt=...)`.
  2. `self.messages.append(response['messages'][-1])` drops intermediate tool-call/tool-result messages from history.
  3. `get_weather` is a hardcoded stub (`{'city': city, 'weather': 'sunny, 22C'}`).
  4. Lowercases user input and lacks error handling or structured `AgentResult` output.
- **Production Integration**: Upgrade using `create_agent(..., system_prompt=..., response_format=AgentResult)` (verified supported in installed `langchain==1.5.2`) across `backend/agents/` and `backend/tools/` (Phase 5).

### 11. `langGraph.py` (39 lines)
- **Concepts Demonstrated**: `StateGraph(Essay)` with `TypedDict`, `START`, `add_node`, `add_edge`, `compile()`, `invoke()`.
- **Limitations**: Toy example returning static strings and hardcoded score `10`.
- **Production Integration**: Pattern reused for `backend/graphs/main_graph.py` (Phase 6) and `backend/graphs/content_graph.py` (Phase 9).

### 12. `conditional_edges.py` (30 lines)
- **Concepts Demonstrated**: `add_conditional_edges` routing dynamically between `'multiply'` and `END`.
- **Bugs & Limitations Identified**: Stray `\` on line 4; uses bare `int` state without max-iteration guardrail.
- **Production Integration**: Conditional routing functions with explicit max-step bounds in `backend/graphs/` (Phases 6 & 9).

### 13. `checkpointers.py` (80 lines)
- **Concepts Demonstrated**: `PostgresSaver.from_conn_string(db_url)`, `checkpointer.setup()`, `create_agent(..., checkpointer=checkpointer)`, `configurable.thread_id`, `get_state()`.
- **Bugs & Limitations Identified**:
  1. Early `return` at line 68 makes lines 70–76 (`PostgresSaver` setup & loop) unreachable dead code.
  2. Hardcoded toggle between `'session_1'` and `'session_2'` only.
  3. No `user_id` namespace isolation on `thread_id`.
- **Production Integration**: Implement checkpointer factory (`InMemorySaver` for dev/test, `PostgresSaver` / `AsyncPostgresSaver` for prod) with `user_id`-scoped `thread_id`s in `backend/memory/checkpointer.py` (Phase 7).

### 14. `summarization_middleware.py` (83 lines)
- **Concepts Demonstrated**: `langchain.agents.middleware.SummarizationMiddleware` with `trigger=("tokens", ...)` and `keep=("messages", ...)` integrated into `create_agent`.
- **Bugs & Limitations Identified**:
  1. Session ID mismatch (`active_session = 'session_3'` vs. `'ch'` toggling `'session_1'`/`'session_2'`).
  2. `trigger=("tokens", 100)` is too aggressive for production and shares the main LLM instead of configurable summarizer settings.
- **Production Integration**: Parameterize thresholds via `Settings`, add cost-efficient summarizer model option, and compose with validation/retry/budget middleware in `backend/middleware/` (Phases 7 & 8).

### 15. `Automated_article_writing & Revision_system.py` (14 lines)
- **Concepts Demonstrated**: `Content(TypedDict)` state definition for article revision (`topic`, `draft`, `score`, `feedback`, `revesion_count`).
- **Bugs & Limitations Identified**:
  1. Unfinished stub — contains only imports and `Content` `TypedDict` with no nodes, prompts, edges, or graph.
  2. Misspelled key `revesion_count` (fix to `revision_count` in production).
- **Production Integration**: Completed in Phase 9 inside `backend/graphs/content_graph.py` (`ContentState`, `ArticleWritingWorkflow`), `backend/schemas/content.py` (`ContentReviewResult`, `RevisionHistoryEntry`, `ArticleWorkflowRequest`, `ArticleWorkflowResponse`), `backend/prompts/templates.py` (`article_writer`, `article_reviewer`, `article_revision`), `backend/agents/content_agent.py` (`run_article_workflow`), and `POST /api/v1/workflows/article`.

### 16. `tempCodeRunnerFile.py` (6 lines)
- **Contents**: 6-line VS Code Code Runner snippet (`vectorstore.add_documents(chunks)` + commented `vectorstore.get()`).
- **Disposition**: Experimental editor artifact; do not reuse.
