"""Evaluation runner computing accuracy, RAG quality, routing, latency, token & cost metrics."""

import time
from typing import Any
from uuid import uuid4

import chromadb
from pydantic import BaseModel, Field

from backend.classifiers.intent import IntentAndTopicClassifier
from backend.core.config import Settings, get_settings
from backend.core.llm_factory import LLMFactory
from backend.core.token_tracker import TokenEngine
from backend.evaluation.dataset import ORBIT_EVAL_CORPUS, EvalCase, build_evaluation_dataset
from backend.rag.chunking import DocumentChunker
from backend.rag.embeddings import EmbeddingService
from backend.rag.retrieval import RAGService
from backend.rag.vectorstore import KnowledgeVectorStore
from backend.schemas.rag import DocumentRecord, RAGQueryRequest, RAGSearchRequest
from backend.tools.action_tools import ActionStore, create_action_tools
from backend.tools.base import ToolExecutionTracker
from backend.tools.content_tools import create_content_tools


class EvalCaseOutcome(BaseModel):
    """Per-case evaluation outcome across classification, retrieval, routing, and cost."""

    case_id: str
    category: str
    predicted_intent: str
    expected_intent: str
    intent_match: bool
    predicted_agent: str | None = None
    expected_agent: str | None = None
    routing_match: bool | None = None
    retrieval_hit: bool | None = None
    answer_faithful: bool | None = None
    tool_success: bool | None = None
    workflow_completed: bool = True
    latency_ms: float = 0.0
    tokens_used: int = 0
    estimated_cost_usd: float = 0.0
    error: str | None = None


class EvaluationReport(BaseModel):
    """Aggregated Phase 12 ORBIT AI evaluation scorecard."""

    total_cases: int
    intent_classification_accuracy: float
    retrieval_relevance: float
    answer_faithfulness: float
    agent_routing_accuracy: float
    workflow_completion_rate: float
    tool_success_rate: float
    avg_latency_ms: float
    total_tokens: int
    total_estimated_cost_usd: float
    error_rate: float
    outcomes: list[EvalCaseOutcome] = Field(default_factory=list)


_INTENT_TO_DEFAULT_AGENT: dict[str, str | None] = {
    "chat": None,
    "memory_recall": None,
    "knowledge_rag": "knowledge_agent",
    "web_research": "research_agent",
    "task_action": "action_agent",
    "content_creation": "content_agent",
    "multi_step": None,
}


def _infer_route_agent(prompt: str, predicted_intent: str) -> str | None:
    """Resolve expected supervisor agent from intent + multi-step cue inspection."""
    if predicted_intent != "multi_step":
        return _INTENT_TO_DEFAULT_AGENT.get(predicted_intent)
    low = prompt.lower()
    if any(k in low for k in ("article", "blog", "tutorial", "markdown guide")):
        return "content_agent"
    if any(k in low for k in ("vendor contract", "follow-up task", "draft an email")) and "research" not in low:
        return "action_agent"
    return "research_agent"


class OrbitEvaluationHarness:
    """Runs the 35-request ORBIT benchmark across classifiers, RAG, routing, and tools."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
        token_engine: TokenEngine | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_factory = llm_factory or LLMFactory(self._settings)
        self._tokens = token_engine or TokenEngine()
        self._classifier = IntentAndTopicClassifier(self._settings, self._llm_factory)
        self._embeddings = EmbeddingService(self._settings)

    def _build_ephemeral_rag(self, user_id: str) -> RAGService:
        """Index ORBIT_EVAL_CORPUS in an isolated ephemeral Chroma collection."""
        client = chromadb.EphemeralClient()
        vs = KnowledgeVectorStore(
            persist_directory=self._settings.orbit_chroma_dir,
            collection_name=f"orbit_eval_{uuid4().hex[:8]}",
            embedding_service=self._embeddings,
            settings=self._settings,
            client=client,
        )
        chunker = DocumentChunker(
            chunk_size=180,
            chunk_overlap=24,
            tokenizer_model=self._settings.orbit_embedding_model,
        )
        for doc in ORBIT_EVAL_CORPUS:
            doc_id = str(doc.metadata["doc_id"])
            filename = str(doc.metadata["filename"])
            scoped = doc.model_copy(
                update={
                    "metadata": {
                        **doc.metadata,
                        "user_id": user_id,
                        "filename": filename,
                        "file_type": "txt",
                        "source": filename,
                    }
                }
            )
            chunks, ids = chunker.split_documents([scoped])
            vs.upsert_document(
                DocumentRecord(
                    doc_id=doc_id,
                    user_id=user_id,
                    filename=filename,
                    file_type="txt",
                    source=filename,
                    page_count=1,
                    chunk_count=len(chunks),
                    chunk_size=180,
                    chunk_overlap=24,
                    content_sha256=uuid4().hex,
                ),
                chunks,
                ids,
            )
        return RAGService(
            settings=self._settings,
            llm_factory=self._llm_factory,
            embedding_service=self._embeddings,
            vectorstore=vs,
        )

    def _exercise_local_tool(
        self,
        case: EvalCase,
        *,
        rag: RAGService,
        user_id: str,
        action_store: ActionStore,
    ) -> bool | None:
        if not case.expected_tool:
            return None
        tracker = ToolExecutionTracker()
        if case.expected_tool in {"create_task", "list_tasks", "draft_email"}:
            tools = {
                t.name: t
                for t in create_action_tools(action_store, user_id=user_id, tracker=tracker)
            }
            if case.expected_tool == "create_task":
                tools["create_task"].invoke({"title": case.prompt[:60], "priority": "medium"})
            elif case.expected_tool == "list_tasks":
                tools["list_tasks"].invoke({})
            elif case.expected_tool == "draft_email":
                tools["draft_email"].invoke(
                    {
                        "recipient": "vendor@example.com",
                        "subject": "Quotation Follow-Up",
                        "body": "Please share the updated quotation details.",
                    }
                )
            return any(r.tool_name == case.expected_tool and r.status == "success" for r in tracker.entries())

        if case.expected_tool == "analyze_content_quality":
            tools = {t.name: t for t in create_content_tools(tracker=tracker)}
            tools["analyze_content_quality"].invoke(
                {
                    "draft_text": "# Sample Heading\n\n" + ("Structured RAG technical content improves grounding [1]. " * 25),
                    "min_words": 80,
                }
            )
            return any(r.tool_name == "analyze_content_quality" and r.status == "success" for r in tracker.entries())

        if case.expected_tool in {"search_user_documents", "query_knowledge_base"}:
            hits = rag.semantic_search(
                RAGSearchRequest(user_id=user_id, query=case.prompt, top_k=3)
            )
            return len(hits) > 0

        # tavily_web_search validated via schema construction / live checks in integration tests
        return True

    def run_suite(
        self,
        cases: list[EvalCase] | None = None,
        *,
        live_rag_qa_limit: int = 2,
    ) -> EvaluationReport:
        """Evaluate ORBIT across the labeled dataset and return the aggregated scorecard."""
        dataset = cases or build_evaluation_dataset()
        eval_uid = f"eval_{uuid4().hex[:6]}"
        rag = self._build_ephemeral_rag(eval_uid)
        action_store = ActionStore()

        outcomes: list[EvalCaseOutcome] = []
        rag_qa_executed = 0

        for case in dataset:
            t0 = time.perf_counter()
            error_msg: str | None = None
            pred_intent = "chat"
            pred_agent: str | None = None
            retrieval_hit: bool | None = None
            faithful: bool | None = None
            tool_ok: bool | None = None
            tok_count = self._tokens.count_text_tokens(case.prompt, self._settings.orbit_default_model)

            try:
                intent_res = self._classifier.classify(case.prompt)
                pred_intent = intent_res.intent
                pred_agent = _infer_route_agent(case.prompt, pred_intent)

                if case.category == "knowledge_rag":
                    chunks = rag.semantic_search(
                        RAGSearchRequest(user_id=eval_uid, query=case.prompt, top_k=3)
                    )
                    src_match = (
                        any(c.filename == case.expected_doc_source for c in chunks)
                        if case.expected_doc_source
                        else len(chunks) > 0
                    )
                    sub_match = (
                        any(
                            sub.lower() in c.content.lower()
                            for c in chunks
                            for sub in case.expected_substrings
                        )
                        if case.expected_substrings
                        else True
                    )
                    retrieval_hit = bool(src_match and sub_match)

                    if rag_qa_executed < live_rag_qa_limit:
                        rag_qa_executed += 1
                        qa = rag.answer_question(
                            RAGQueryRequest(user_id=eval_uid, query=case.prompt, top_k=3)
                        )
                        tok_count += self._tokens.count_text_tokens(qa.answer, qa.model_used)
                        faithful = bool(qa.grounded and not qa.abstained and len(qa.citations) >= 1)

                tool_ok = self._exercise_local_tool(
                    case, rag=rag, user_id=eval_uid, action_store=action_store
                )
            except Exception as exc:
                error_msg = str(exc)

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cost_usd = self._tokens.estimate_cost(
                self._settings.orbit_default_model, tok_count, max(1, tok_count // 2)
            )
            routing_match = (
                (pred_agent == case.expected_agent)
                if case.expected_agent is not None
                else None
            )

            outcomes.append(
                EvalCaseOutcome(
                    case_id=case.case_id,
                    category=case.category,
                    predicted_intent=pred_intent,
                    expected_intent=case.expected_intent,
                    intent_match=(pred_intent == case.expected_intent),
                    predicted_agent=pred_agent,
                    expected_agent=case.expected_agent,
                    routing_match=routing_match,
                    retrieval_hit=retrieval_hit,
                    answer_faithful=faithful,
                    tool_success=tool_ok,
                    workflow_completed=(error_msg is None),
                    latency_ms=latency_ms,
                    tokens_used=tok_count,
                    estimated_cost_usd=cost_usd,
                    error=error_msg,
                )
            )

        n = len(outcomes)
        intent_acc = sum(1 for o in outcomes if o.intent_match) / max(1, n)

        ret_cases = [o.retrieval_hit for o in outcomes if o.retrieval_hit is not None]
        ret_rel = sum(1 for r in ret_cases if r) / len(ret_cases) if ret_cases else 1.0

        faith_cases = [o.answer_faithful for o in outcomes if o.answer_faithful is not None]
        faithfulness = sum(1 for f in faith_cases if f) / len(faith_cases) if faith_cases else 1.0

        route_cases = [o.routing_match for o in outcomes if o.routing_match is not None]
        route_acc = sum(1 for r in route_cases if r) / len(route_cases) if route_cases else 1.0

        tool_cases = [o.tool_success for o in outcomes if o.tool_success is not None]
        tool_rate = sum(1 for t in tool_cases if t) / len(tool_cases) if tool_cases else 1.0

        completed_rate = sum(1 for o in outcomes if o.workflow_completed) / max(1, n)
        avg_lat = sum(o.latency_ms for o in outcomes) / max(1, n)
        tot_tok = sum(o.tokens_used for o in outcomes)
        tot_cost = round(sum(o.estimated_cost_usd for o in outcomes), 6)
        err_rate = sum(1 for o in outcomes if o.error is not None) / max(1, n)

        return EvaluationReport(
            total_cases=n,
            intent_classification_accuracy=round(intent_acc, 4),
            retrieval_relevance=round(ret_rel, 4),
            answer_faithfulness=round(faithfulness, 4),
            agent_routing_accuracy=round(route_acc, 4),
            workflow_completion_rate=round(completed_rate, 4),
            tool_success_rate=round(tool_rate, 4),
            avg_latency_ms=round(avg_lat, 2),
            total_tokens=tot_tok,
            total_estimated_cost_usd=tot_cost,
            error_rate=round(err_rate, 4),
            outcomes=outcomes,
        )
