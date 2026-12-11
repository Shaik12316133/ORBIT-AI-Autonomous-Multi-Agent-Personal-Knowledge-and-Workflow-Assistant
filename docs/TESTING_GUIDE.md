# ORBIT AI — Testing & Evaluation Guide

## Test Suite Architecture
ORBIT tests cover unit invariants, real database & vector store persistence, live Groq/Tavily/Hugging Face integrations, MCP stdio subprocesses, UI boundary separation, end-to-end user scenarios, and quantitative evaluation:

- **Core & LLM Engine**: `tests/test_config.py`, `tests/test_logging.py`, `tests/test_prompts.py`, `tests/test_llm_factory.py`, `tests/test_chat_service.py`, `tests/test_token_tracker.py`, `tests/test_conversation_manager.py`, `tests/test_conversations_api.py`, `tests/test_api.py`
- **Classification & Planning**: `tests/test_classifiers.py`, `tests/test_planning_api.py`, `tests/test_mvp_orchestrator.py`
- **RAG & Retrieval Benchmarking**: `tests/test_rag.py`, `tests/test_rag_evaluation.py`, `tests/test_knowledge_api.py`
- **Specialist Agents, Supervisor & Content Loop**: `tests/test_tools.py`, `tests/test_agents.py`, `tests/test_supervisor_workflow.py`, `tests/test_content_workflow.py`
- **Persistence, Middleware, MCP & UI**: `tests/test_persistence_memory.py`, `tests/test_middleware.py`, `tests/test_mcp.py`, `tests/test_ui_and_api.py`
- **Phase 12 Evaluation & 18 E2E Scenarios**: `tests/test_evaluation.py`, `tests/test_integration_e2e.py`

## Running Verification Suites

### Phase 12 Integration & Evaluation Suite
```powershell
$venvPy = "C:\Users\babas\.virtualenvs\AI_Engineering-o_SsKqzP\Scripts\python.exe"
& $venvPy -m pytest tests/test_evaluation.py tests/test_integration_e2e.py -v
```

### Fast Deterministic / Local Verification (Zero Upstream LLM Quota Spend)
```powershell
& $venvPy -m pytest tests/test_config.py tests/test_logging.py tests/test_prompts.py tests/test_token_tracker.py tests/test_tools.py tests/test_ui_and_api.py -v
```

### Standalone 35-Request Evaluation CLI
```powershell
& $venvPy scripts/run_evaluation.py
```

### Evaluation Metrics Tracked (`EvaluationReport`)
- `intent_classification_accuracy`: Agreement between `IntentAndTopicClassifier` and labeled intents across all 35 cases.
- `retrieval_relevance`: Source document + target answer substring hit rate in Hybrid Chroma+BM25 retrieval.
- `answer_faithfulness`: Grounded, non-abstaining, citation-backed RAG answers.
- `agent_routing_accuracy`: Supervisor specialist selection match across tool/delegation requests.
- `workflow_completion_rate` & `error_rate`: Unhandled execution failures.
- `tool_success_rate`: Validated tool execution pass ratio.
- `avg_latency_ms`, `total_tokens`, `total_estimated_cost_usd`: Execution timing and `TokenEngine` cost accounting.
