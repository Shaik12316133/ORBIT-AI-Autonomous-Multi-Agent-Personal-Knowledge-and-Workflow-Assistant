"""35-request labeled evaluation dataset and reference corpus for ORBIT AI."""

from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from backend.schemas.planning import AgentName, IntentLabel


class EvalCase(BaseModel):
    """Single benchmark test request with expected intent, source, tool, and routing."""

    case_id: str
    category: IntentLabel
    prompt: str
    expected_intent: IntentLabel
    expected_agent: AgentName | None = None
    expected_doc_source: str | None = None
    expected_substrings: list[str] = Field(default_factory=list)
    expected_tool: str | None = None
    requires_approval: bool = False


ORBIT_EVAL_CORPUS: list[Document] = [
    Document(
        page_content=(
            "ORBIT Deployment Checklist: Every release candidate must pass pytest unit and "
            "integration tests, verify secret redaction in logs, and keep Groq API keys in environment variables."
        ),
        metadata={"doc_id": "eval_doc_deploy", "filename": "deployment_policy.md", "page": 1},
    ),
    Document(
        page_content=(
            "ORBIT Architecture Overview: Short-term thread state uses LangGraph PostgresSaver, "
            "while durable preferences live in user-isolated long-term memory retrieved with all-MiniLM-L6-v2."
        ),
        metadata={"doc_id": "eval_doc_arch", "filename": "architecture_notes.md", "page": 1},
    ),
    Document(
        page_content=(
            "Q4 Vendor Contract Summary: Apex Cloud Hosting costs $420 per month with 99.95% SLA, "
            "and requires VP finance written approval before renewal."
        ),
        metadata={"doc_id": "eval_doc_vendor", "filename": "vendor_contract.txt", "page": 2},
    ),
]


def build_evaluation_dataset() -> list[EvalCase]:
    """Return 35 diverse labeled evaluation cases covering all ORBIT capabilities."""
    return [
        # --- Chat (5) ---
        EvalCase(
            case_id="eval_01",
            category="chat",
            prompt="Hello ORBIT, briefly explain what you can help me with today.",
            expected_intent="chat",
        ),
        EvalCase(
            case_id="eval_02",
            category="chat",
            prompt="Explain the difference between synchronous and asynchronous Python functions.",
            expected_intent="chat",
        ),
        EvalCase(
            case_id="eval_03",
            category="chat",
            prompt="What is dependency injection in FastAPI in two concise sentences?",
            expected_intent="chat",
        ),
        EvalCase(
            case_id="eval_04",
            category="chat",
            prompt="Give me a simple analogy for how a hash map achieves O(1) lookups.",
            expected_intent="chat",
        ),
        EvalCase(
            case_id="eval_05",
            category="chat",
            prompt="Thanks for the explanation, that really helped clear things up!",
            expected_intent="chat",
        ),
        # --- Knowledge / RAG (6) ---
        EvalCase(
            case_id="eval_06",
            category="knowledge_rag",
            prompt="According to my uploaded deployment_policy.md document, what must every release candidate pass?",
            expected_intent="knowledge_rag",
            expected_agent="knowledge_agent",
            expected_doc_source="deployment_policy.md",
            expected_substrings=["pytest"],
            expected_tool="query_knowledge_base",
        ),
        EvalCase(
            case_id="eval_07",
            category="knowledge_rag",
            prompt="From my uploaded architecture_notes.md file, which checkpointer stores short-term thread state?",
            expected_intent="knowledge_rag",
            expected_agent="knowledge_agent",
            expected_doc_source="architecture_notes.md",
            expected_substrings=["PostgresSaver"],
            expected_tool="query_knowledge_base",
        ),
        EvalCase(
            case_id="eval_08",
            category="knowledge_rag",
            prompt="Search my uploaded vendor_contract.txt document for the Apex Cloud Hosting monthly price.",
            expected_intent="knowledge_rag",
            expected_agent="knowledge_agent",
            expected_doc_source="vendor_contract.txt",
            expected_substrings=["420"],
            expected_tool="search_user_documents",
        ),
        EvalCase(
            case_id="eval_09",
            category="knowledge_rag",
            prompt="What SLA percentage is stated in the uploaded vendor contract document?",
            expected_intent="knowledge_rag",
            expected_agent="knowledge_agent",
            expected_doc_source="vendor_contract.txt",
            expected_substrings=["99.95%"],
            expected_tool="query_knowledge_base",
        ),
        EvalCase(
            case_id="eval_10",
            category="knowledge_rag",
            prompt="In the documents I uploaded, which embedding model retrieves long-term memory?",
            expected_intent="knowledge_rag",
            expected_agent="knowledge_agent",
            expected_doc_source="architecture_notes.md",
            expected_substrings=["all-MiniLM-L6-v2"],
            expected_tool="search_user_documents",
        ),
        EvalCase(
            case_id="eval_11",
            category="knowledge_rag",
            prompt="According to deployment_policy.md in my files, where should Groq API keys be stored?",
            expected_intent="knowledge_rag",
            expected_agent="knowledge_agent",
            expected_doc_source="deployment_policy.md",
            expected_substrings=["environment"],
            expected_tool="query_knowledge_base",
        ),
        # --- Web Research (5) ---
        EvalCase(
            case_id="eval_12",
            category="web_research",
            prompt="Search the web for the latest LangGraph Python release notes and summarize new features.",
            expected_intent="web_research",
            expected_agent="research_agent",
            expected_tool="tavily_web_search",
        ),
        EvalCase(
            case_id="eval_13",
            category="web_research",
            prompt="Research online the top open-source vector databases in 2026 and compare their indexing tradeoffs.",
            expected_intent="web_research",
            expected_agent="research_agent",
            expected_tool="tavily_web_search",
        ),
        EvalCase(
            case_id="eval_14",
            category="web_research",
            prompt="Look up current FastAPI official documentation for lifespan event handlers.",
            expected_intent="web_research",
            expected_agent="research_agent",
            expected_tool="tavily_web_search",
        ),
        EvalCase(
            case_id="eval_15",
            category="web_research",
            prompt="Find and compare pricing tiers for three static website hosting platforms online.",
            expected_intent="web_research",
            expected_agent="research_agent",
            expected_tool="tavily_web_search",
        ),
        EvalCase(
            case_id="eval_16",
            category="web_research",
            prompt="Search the internet for Model Context Protocol Python SDK transport options.",
            expected_intent="web_research",
            expected_agent="research_agent",
            expected_tool="tavily_web_search",
        ),
        # --- Task & Action (6) ---
        EvalCase(
            case_id="eval_17",
            category="task_action",
            prompt="Create a high priority task to renew the SSL certificate tomorrow.",
            expected_intent="task_action",
            expected_agent="action_agent",
            expected_tool="create_task",
        ),
        EvalCase(
            case_id="eval_18",
            category="task_action",
            prompt="Remind me to follow up with the hotel tomorrow and draft an email requesting a revised quotation.",
            expected_intent="task_action",
            expected_agent="action_agent",
            expected_tool="draft_email",
            requires_approval=True,
        ),
        EvalCase(
            case_id="eval_19",
            category="task_action",
            prompt="Add a task to prepare sprint retrospective slides by Friday.",
            expected_intent="task_action",
            expected_agent="action_agent",
            expected_tool="create_task",
        ),
        EvalCase(
            case_id="eval_20",
            category="task_action",
            prompt="Draft an email to procurement@vendor.example asking for updated invoice terms.",
            expected_intent="task_action",
            expected_agent="action_agent",
            expected_tool="draft_email",
            requires_approval=True,
        ),
        EvalCase(
            case_id="eval_21",
            category="task_action",
            prompt="List my current pending tasks and schedule a task to review database backups.",
            expected_intent="task_action",
            expected_agent="action_agent",
            expected_tool="list_tasks",
        ),
        EvalCase(
            case_id="eval_22",
            category="task_action",
            prompt="Schedule a reminder for Monday to submit the quarterly engineering budget report.",
            expected_intent="task_action",
            expected_agent="action_agent",
            expected_tool="create_task",
        ),
        # --- Content Creation (5) ---
        EvalCase(
            case_id="eval_23",
            category="content_creation",
            prompt="Write a detailed technical article explaining the advantages of hybrid RAG architecture.",
            expected_intent="content_creation",
            expected_agent="content_agent",
            expected_tool="analyze_content_quality",
        ),
        EvalCase(
            case_id="eval_24",
            category="content_creation",
            prompt="Draft an executive engineering report on reducing LLM inference latency in production.",
            expected_intent="content_creation",
            expected_agent="content_agent",
            expected_tool="analyze_content_quality",
        ),
        EvalCase(
            case_id="eval_25",
            category="content_creation",
            prompt="Write a tutorial blog post about designing structured outputs with Pydantic v2.",
            expected_intent="content_creation",
            expected_agent="content_agent",
            expected_tool="analyze_content_quality",
        ),
        EvalCase(
            case_id="eval_26",
            category="content_creation",
            prompt="Compose a structured technical summary comparing dense embeddings and BM25 lexical search.",
            expected_intent="content_creation",
            expected_agent="content_agent",
            expected_tool="analyze_content_quality",
        ),
        EvalCase(
            case_id="eval_27",
            category="content_creation",
            prompt="Generate a polished Markdown guide for onboarding developers to FastAPI services.",
            expected_intent="content_creation",
            expected_agent="content_agent",
            expected_tool="analyze_content_quality",
        ),
        # --- Memory Recall (4) ---
        EvalCase(
            case_id="eval_28",
            category="memory_recall",
            prompt="What technologies did we decide to use in my previous ORBIT project discussions?",
            expected_intent="memory_recall",
        ),
        EvalCase(
            case_id="eval_29",
            category="memory_recall",
            prompt="Do you remember my preferred Python code formatting and backend database choices?",
            expected_intent="memory_recall",
        ),
        EvalCase(
            case_id="eval_30",
            category="memory_recall",
            prompt="Remind me what decisions we made earlier regarding our deployment preferences.",
            expected_intent="memory_recall",
        ),
        EvalCase(
            case_id="eval_31",
            category="memory_recall",
            prompt="Recall the budget constraints I shared with you in our earlier conversation.",
            expected_intent="memory_recall",
        ),
        # --- Multi-Step Orchestration (4) ---
        EvalCase(
            case_id="eval_32",
            category="multi_step",
            prompt="I am planning to open a small business. Research three website development services, compare pricing, and prepare an email asking for quotations.",
            expected_intent="multi_step",
            expected_agent="research_agent",
            requires_approval=True,
        ),
        EvalCase(
            case_id="eval_33",
            category="multi_step",
            prompt="Search the web for RAG best practices, check my uploaded architecture notes, and write a comprehensive technical article.",
            expected_intent="multi_step",
            expected_agent="content_agent",
        ),
        EvalCase(
            case_id="eval_34",
            category="multi_step",
            prompt="Check my uploaded vendor contract requirements, create a renewal follow-up task for tomorrow, and draft an email to finance.",
            expected_intent="multi_step",
            expected_agent="action_agent",
            requires_approval=True,
        ),
        EvalCase(
            case_id="eval_35",
            category="multi_step",
            prompt="Research current AI agent evaluation metrics online and compile a structured technical report with tasks for next sprint.",
            expected_intent="multi_step",
            expected_agent="research_agent",
        ),
    ]
