"""Application configuration loaded from environment variables using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed environment configuration for ORBIT AI."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    orbit_env: Literal["development", "test", "production"] = "development"
    orbit_app_name: str = "ORBIT AI"
    orbit_app_version: str = "0.1.0"
    orbit_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # Provider credentials (stored as SecretStr so values are masked in logs/repr)
    groq_api_key: SecretStr | None = Field(default=None, alias="GROQ_API_KEY")
    hf_token: SecretStr | None = Field(default=None, alias="HF_TOKEN")
    tavily_api_key: SecretStr | None = Field(default=None, alias="TAVILY_API_KEY")
    database_url: SecretStr | None = Field(default=None, alias="DATABASE_URL")

    # LLM provider & default generation parameters
    orbit_llm_provider: str = "groq"
    orbit_default_model: str = "openai/gpt-oss-120b"
    orbit_fallback_model: str = "openai/gpt-oss-20b"
    orbit_secondary_fallback_model: str | None = "qwen/qwen3.8-27b"
    orbit_summarizer_model: str | None = "openai/gpt-oss-20b"
    orbit_default_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    orbit_default_max_tokens: int = Field(default=2048, ge=1, le=32768)
    orbit_request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    orbit_max_retries: int = Field(default=2, ge=0, le=5)

    # Phase 2: Conversation, context window & summarization controls
    orbit_context_window_tokens: int = Field(default=8192, ge=512, le=131072)
    orbit_sliding_window_messages: int = Field(default=12, ge=2, le=200)
    orbit_summarization_trigger_tokens: int = Field(default=3000, ge=100, le=100000)
    orbit_summarization_keep_messages: int = Field(default=6, ge=2, le=100)
    orbit_session_token_budget: int = Field(default=100000, ge=0)

    # Phase 3: Classification & structured task planning controls
    orbit_nli_model: str = "typeform/distilbert-base-uncased-mnli"
    orbit_sentiment_model: str = "typeform/distilbert-base-uncased-mnli"
    orbit_sentiment_strategy: Literal["nli", "sequence_classification"] = "nli"
    orbit_intent_confidence_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    orbit_intent_margin_threshold: float = Field(default=0.08, ge=0.0, le=1.0)
    orbit_sentiment_confidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    orbit_planner_model: str | None = "openai/gpt-oss-20b"
    orbit_planner_fallback_model: str | None = "openai/gpt-oss-120b"
    orbit_use_postgres_checkpointer: bool = False

    # Phase 7: Memory & PostgreSQL persistence controls
    orbit_persistence_backend: Literal["memory", "postgres"] = "postgres"
    orbit_pg_pool_min_size: int = Field(default=1, ge=1, le=20)
    orbit_pg_pool_max_size: int = Field(default=8, ge=1, le=50)
    orbit_long_term_min_importance: float = Field(default=0.45, ge=0.0, le=1.0)
    orbit_long_term_top_k: int = Field(default=5, ge=1, le=20)

    # Phase 8: Middleware & Reliability Engine controls
    orbit_agent_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    orbit_max_tool_calls_per_run: int = Field(default=10, ge=1, le=100)
    orbit_request_token_budget: int = Field(default=16000, ge=256, le=200000)
    orbit_retry_max_attempts: int = Field(default=2, ge=1, le=5)
    orbit_retry_base_delay_seconds: float = Field(default=0.3, ge=0.0, le=10.0)
    orbit_enable_safety_middleware: bool = True
    orbit_enable_summarization_middleware: bool = True

    # Phase 10: Model Context Protocol (MCP) controls
    orbit_mcp_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    orbit_mcp_require_approval_for_mutations: bool = False

    # Phase 4: Embeddings & RAG Knowledge Engine controls
    orbit_rag_backend: Literal["auto", "chroma", "pgvector"] = "auto"
    orbit_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    orbit_chroma_dir: str = str(PROJECT_ROOT / "data" / "chroma")
    orbit_documents_dir: str = str(PROJECT_ROOT / "data" / "documents")
    orbit_chroma_collection: str = "orbit_knowledge"
    orbit_rag_chunk_size: int = Field(default=220, ge=50, le=4000)
    orbit_rag_chunk_overlap: int = Field(default=32, ge=0, le=1000)
    orbit_rag_top_k: int = Field(default=4, ge=1, le=20)
    orbit_rag_min_similarity: float = Field(default=0.20, ge=0.0, le=1.0)
    orbit_rag_enable_hybrid: bool = True
    orbit_rag_enable_reranker: bool = True
    orbit_rag_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    orbit_rag_enable_mmr: bool = True
    orbit_rag_mmr_lambda: float = Field(default=0.75, ge=0.0, le=1.0)
    orbit_rag_candidate_multiplier: int = Field(default=3, ge=1, le=10)

    # Future scalable open-source API endpoints (used when enabled)
    orbit_ollama_base_url: str | None = None
    orbit_ollama_api_key: SecretStr | None = Field(default=None, alias="OLLAMA_API_KEY")
    orbit_ollama_default_model: str = "llama3.1:8b"
    orbit_hf_endpoint_url: str | None = None
    orbit_hf_default_model: str = "Qwen/Qwen2.5-72B-Instruct"
    orbit_fallback_provider: str | None = None
    orbit_fallback_provider_model: str | None = None

    def get_secret_values(self) -> list[str]:
        """Return non-empty raw secret strings for log redaction."""
        secrets: list[str] = []
        for secret_field in (
            self.groq_api_key,
            self.hf_token,
            self.tavily_api_key,
            self.database_url,
            self.orbit_ollama_api_key,
        ):
            if secret_field is not None:
                val = secret_field.get_secret_value().strip()
                if val:
                    secrets.append(val)
        return secrets


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
