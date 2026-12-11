# ORBIT AI — Final System Architecture

## End-to-End Architecture

```text
+-------------------------------------------------------------------+
|                   Streamlit Workspace (frontend/)                 |
|     streamlit_app.py  --->  OrbitAPIClient (HTTP / SSE only)      |
+---------------------------------+---------------------------------+
                                  | HTTP / JSON / SSE
                                  v
+-------------------------------------------------------------------+
|                   FastAPI Gateway (backend/main.py)               |
|  chat | conversations | planning | knowledge | agents | workflows  |
|  memory | metrics & logs | mcp | health                           |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|             MiddlewarePipeline (backend/middleware/)               |
|  Validation -> Safety -> Token Budget -> Timeout -> Retry -> Logs  |
|  ModelFallbackMiddleware (Groq 120B/20B/Qwen, optional HF/Ollama)  |
+---------------------------------+---------------------------------+
                                  |
         +------------------------+------------------------+
         |                                                 |
         v                                                 v
+-----------------------------+               +-----------------------------+
|  InputProcessingService     |               |  LangGraph Orchestrators    |
|  - HF NLI Sentiment         |               |  - OrbitMultiAgentWorkflow  |
|  - NLI + LLM Intent/Topic   |               |    (Supervisor + Send +     |
|  - Pydantic TaskPlan        |               |     interrupt() Approvals)  |
+-----------------------------+               |  - ArticleWritingWorkflow   |
                                              |    (Research->Write->Review |
                                              |     <->Revision Subgraph)   |
                                              +--------------+--------------+
                                                             |
        +--------------------+--------------------+----------+--------+
        |                    |                    |                   |
        v                    v                    v                   v
+---------------+   +----------------+   +----------------+   +----------------+
| KnowledgeAgent|   | ResearchAgent  |   |  ActionAgent   |   |  ContentAgent  |
+-------+-------+   +--------+-------+   +--------+-------+   +--------+-------+
        |                    |                    |                    |
        v                    v                    v                    v
+------------------------------------------------------------------------------+
|         Tool Layer (backend/tools/)  &  MCP Client (ORBITMCPClient)          |
|  Native Validated Tools  <--->  mcp_servers/{knowledge,research,task}_server |
+-------+--------------------+--------------------+----------------------------+
        |                    |                    |
        v                    v                    v
   ChromaDB +           Tavily Search       PostgreSQL (`orbit_ai`):
   MiniLM + BM25 +      + SSRF-Safe         - PostgresSaver Checkpoints
   CrossEncoder + MMR   HTTP Fetch          - Long-Term Semantic Memory
                                            - Thread Ownership Metadata
```

## Module Responsibilities Summary
- **Interface (`frontend/`)**: Thin presentation layer strictly separated from `backend/` logic.
- **Gateway (`backend/api/`)**: Versioned REST/SSE endpoints with centralized `OrbitError` JSON exception handling.
- **Core (`backend/core/`)**: Environment-driven `Settings`, `SecretRedactingFilter` + log ring buffer, `LLMFactory`, and `TokenEngine`.
- **Classifiers (`backend/classifiers/`)**: Dedicated CPU Hugging Face NLI pipelines separated from structured Groq planning.
- **RAG (`backend/rag/`)**: Hybrid retrieval pipeline (`all-MiniLM-L6-v2` + Hugging Face Fast Tokenizer chunking + ChromaDB + BM25 RRF + `ms-marco-MiniLM-L-6-v2` CrossEncoder + MMR).
- **Agents & Graphs (`backend/agents/`, `backend/graphs/`)**: Uniform `AgentResult` contracts, dynamic supervisor routing, human-in-the-loop `interrupt()` approval pauses, and cyclic article revision.
- **Memory (`backend/memory/`, `backend/database/`)**: Separate short-term thread checkpoints (`PostgresSaver`) and selective long-term user memories (`LongTermMemoryManager`), strictly scoped by `user_id`.
- **MCP (`mcp_servers/`, `backend/services/mcp_client.py`)**: Official `mcp>=2.3.0` stdio and in-process servers guarded by allowlists, JSON Schema validation, path-traversal blocking, and explicit mutation approval.
