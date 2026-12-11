# ORBIT AI — Technology Stack & Environment Audit

## 1. Host Environment

| Attribute | Observed Value | Implications for ORBIT |
|---|---|---|
| **OS** | Windows 11 | Use `pathlib.Path`, avoid POSIX shell assumptions, support PowerShell scripts |
| **Memory** | 16 GB RAM | Keep local NLP models lightweight and lazy-loaded as singletons |
| **GPU** | AMD (`torch 2.15.0+cpu`, `cuda: False`) | Run embeddings & NLI on CPU; delegate all LLM inference to remote Groq API |
| **Python** | `3.14.7` (Pipenv env `AI_Engineering-o_SsKqzP`) | Verify wheel compatibility before adding new packages |
| **PostgreSQL** | `postgresql-x64-19` Windows service (`Running`) | Local Postgres instance ready for `PostgresSaver`, `PostgresStore`, and app tables |

## 2. Installed vs. Needed Packages

### Currently Installed in `AI_Engineering-o_SsKqzP`
| Component | Package | Installed Version | Role in ORBIT |
|---|---|---|---|
| **LLM Provider** | `groq` / `langchain-groq` | `1.7.0` / `1.2.1` | Remote LLM inference (`openai/gpt-oss-20b` + configurable fallbacks) |
| **OpenAI-compat SDK** | `openai` | `3.65.0` | Legacy reference (`chat_bot.py`); standardize on `langchain-groq` + `groq` |
| **LLM Abstraction** | `langchain` / `langchain-core` | `1.5.2` / `1.9.1` | `create_agent`, prompts, LCEL, tools, `SummarizationMiddleware` |
| **Orchestration** | `langgraph` / `langgraph-prebuilt` | `1.2.25` / `1.1.3` | `StateGraph`, supervisor routing, conditional edges, interrupts |
| **Persistence** | `langgraph-checkpoint` / `langgraph-checkpoint-postgres` | `4.3.2` / `3.2.1` | `InMemorySaver`, `PostgresSaver`, `AsyncPostgresSaver`, `PostgresStore` |
| **Postgres Driver** | `psycopg` / `psycopg-binary` / `psycopg-pool` | `3.3.9` / `3.3.9` / `3.3.3` | Sync/async PostgreSQL connectivity |
| **Classification** | `transformers` / `torch` | `5.26.0` / `2.15.0+cpu` | Zero-shot NLI (`typeform/distilbert-base-uncased-mnli`) & sentiment |
| **Embeddings** | `sentence-transformers` / `langchain-huggingface` | `6.3.0` / `1.3.0` | `sentence-transformers/all-MiniLM-L6-v2` (384-dim vectors) |
| **Vector DB** | `chromadb` / `langchain-chroma` | `1.5.9` / `1.2.0` | Local persistent document & chunk storage (`data/chroma/`) |
| **Document Parsing** | `pypdf` / `langchain-text-splitters` | `7.2.0` / `1.2.0` | PDF extraction & token-aware recursive splitting |
| **Web Search** | `langchain-tavily` | `0.2.18` | Tavily web search tool for `ResearchAgent` |
| **Validation & Config** | `pydantic` / `pydantic-settings` | `2.14.4` / `2.16.4` | Schemas, structured output contracts, typed `.env` config |
| **Token Counting** | `tiktoken` | `0.14.0` | Prompt/history token estimation & window management |
| **Frontend & ASGI** | `streamlit` / `uvicorn` / `starlette` | `1.67.0` / `0.55.0` / `1.10.0` | Initial UI & ASGI server runtime |
| **Env Loading** | `python-dotenv` | `1.2.4` | `.env` file loading (prefer over `dotenv==0.9.9` wrapper) |

### Packages to Add in Subsequent Phases
| Package | Target Phase | Purpose | Cost / Alternative Notes |
|---|---|---|---|
| `fastapi` | Phase 1 | Application gateway REST/SSE APIs (`starlette` & `uvicorn` already present) | Free OSS |
| `pytest`, `pytest-asyncio` | Phase 1 | Automated unit, integration & async test suite (`httpx==0.29.0` already installed) | Free OSS |
| `mcp` | Phase 10 | Official Model Context Protocol Python SDK for servers & client | Free OSS |
| `trafilatura` or `beautifulsoup4` *(optional)* | Phase 5 / 10 | Clean HTML text extraction if Tavily `include_raw_content` is insufficient | Free OSS; evaluate in Phase 5 |

## 3. Verified API Compatibility Notes (Observed in Local Env)

- `langchain.agents.create_agent` (`langchain==1.5.2`) returns a LangGraph `CompiledStateGraph` and accepts `model`, `tools`, `system_prompt`, `middleware`, `response_format`, `state_schema`, `context_schema`, `checkpointer`, `store`, `interrupt_before`, and `interrupt_after`.
- `langchain.agents.middleware.SummarizationMiddleware` accepts `model`, `trigger` (e.g., `("tokens", N)` or `("fraction", f)`), `keep` (e.g., `("messages", K)`), `token_counter`, `summary_prompt`, `trim_tokens_to_summarize`, and `summarizer`.
- `langgraph.checkpoint.postgres.PostgresSaver` and `langgraph.checkpoint.postgres.aio.AsyncPostgresSaver`, as well as `langgraph.store.postgres.base.PostgresStore`, are present in `langgraph-checkpoint-postgres==3.2.1`.

## 4. Environment Variables (`.env.example` Blueprint)

Based on `legacy_course_code/.env` keys and ORBIT requirements:
- `GROQ_API_KEY` — Required for Groq LLM inference.
- `TAVILY_API_KEY` — Optional/primary web search key for `ResearchAgent` (alongside open-source search tools like DuckDuckGo / `ddgs` where desired).
- `HF_TOKEN` — Optional Hugging Face hub token for faster/authenticated model downloads.
- `DATABASE_URL` — PostgreSQL connection string pointing to a dedicated `orbit_ai` database on the local `postgresql-x64-19` service.
- `ORBIT_ENV` — `development` | `test` | `production`.
- `ORBIT_LLM_PROVIDER` — Active provider key in `llm_factory` (`groq` default; `"huggingface"` and `"ollama"` remote HTTP wrappers also pre-registered).
- `ORBIT_FALLBACK_PROVIDER` / `ORBIT_FALLBACK_PROVIDER_MODEL` — Optional remote cross-provider fallback (e.g., `huggingface` or `ollama`) after same-provider fallbacks.
- `ORBIT_HF_DEFAULT_MODEL` / `ORBIT_HF_ENDPOINT_URL` — Remote Hugging Face Inference model or dedicated Endpoint URL.
- `ORBIT_OLLAMA_BASE_URL` / `ORBIT_OLLAMA_DEFAULT_MODEL` / `OLLAMA_API_KEY` — Remote Ollama `/api/chat` HTTP server configuration.
- `ORBIT_DEFAULT_MODEL` — Primary larger-parameter open-weight model ID (default `openai/gpt-oss-120b`).
- `ORBIT_FALLBACK_MODEL` — Smaller fast open-weight fallback model ID (default `openai/gpt-oss-20b`).
- `ORBIT_PLANNER_MODEL` / `ORBIT_PLANNER_FALLBACK_MODEL` — Structured JSON planning & classification models (`120b` primary, `20b` fallback).
- `ORBIT_SUMMARIZER_MODEL` — Lightweight model for rolling summarization & selective memory extraction (`openai/gpt-oss-20b`).
- `ORBIT_CHROMA_DIR` — Path to Chroma persistence directory (default `./data/chroma`).
