"""Tests for LLMFactory provider registry and ChatGroq instantiation."""

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import ChatHuggingFace
from pydantic import BaseModel, Field, SecretStr

from backend.core.config import Settings, get_settings
from backend.core.exceptions import ProviderNotConfiguredError, UnsupportedProviderError
from backend.core.llm_factory import LLMConfig, LLMFactory
from backend.core.providers import OllamaAPIChatModel


def test_llm_factory_creates_chat_groq_with_overrides() -> None:
    settings = Settings(
        _env_file=None,
        GROQ_API_KEY=SecretStr("gsk_configured_key_for_factory_test"),
        ORBIT_DEFAULT_MODEL="openai/gpt-oss-20b",
    )
    factory = LLMFactory(settings)

    assert "groq" in factory.available_providers()
    readiness = factory.check_provider_readiness("groq")
    assert readiness["configured"] is True

    model = factory.create_chat_model(
        LLMConfig(temperature=0.1, max_tokens=128)
    )
    assert isinstance(model, ChatGroq)
    assert model.model_name == "openai/gpt-oss-20b"
    assert model.temperature == 0.1
    assert model.max_tokens == 128


def test_llm_factory_raises_when_api_key_missing() -> None:
    settings = Settings(_env_file=None, GROQ_API_KEY=None)
    factory = LLMFactory(settings)

    readiness = factory.check_provider_readiness("groq")
    assert readiness["configured"] is False

    with pytest.raises(ProviderNotConfiguredError):
        factory.create_chat_model()


def test_llm_factory_rejects_unknown_provider() -> None:
    factory = LLMFactory(get_settings())
    with pytest.raises(UnsupportedProviderError):
        factory.create_chat_model(LLMConfig(provider="unknown_provider"))


class _PingSchema(BaseModel):
    status: str = Field(..., min_length=1)
    note: str = Field(..., min_length=1)


def test_llm_factory_structured_fallback_to_smaller_model_live() -> None:
    settings = get_settings().model_copy(
        update={
            "orbit_default_model": "nonexistent/unavailable-primary-model",
            "orbit_fallback_model": "openai/gpt-oss-20b",
        }
    )
    factory = LLMFactory(settings)
    parsed, model_used, fallback_used = factory.invoke_structured_with_fallback(
        _PingSchema,
        [
            SystemMessage(content="Return status='ok' and a short note."),
            HumanMessage(content="Ping"),
        ],
        config=LLMConfig(temperature=0.0, max_tokens=256),
    )
    assert parsed.status.lower() == "ok"
    assert model_used in {"openai/gpt-oss-20b", "qwen/qwen3.8-27b"}
    assert fallback_used is True


def test_huggingface_and_ollama_providers_registered_and_configurable() -> None:
    settings = Settings(
        _env_file=None,
        GROQ_API_KEY=SecretStr("gsk_test"),
        HF_TOKEN=SecretStr("hf_test_token_123456"),
        ORBIT_OLLAMA_BASE_URL="https://ollama.example.com",
        ORBIT_FALLBACK_PROVIDER="huggingface",
        ORBIT_FALLBACK_PROVIDER_MODEL="Qwen/Qwen2.5-72B-Instruct",
    )
    factory = LLMFactory(settings)

    assert set(factory.available_providers()) >= {"groq", "huggingface", "ollama"}

    hf_llm = factory.create_chat_model(LLMConfig(provider="huggingface"))
    assert isinstance(hf_llm, ChatHuggingFace)

    ollama_llm = factory.create_chat_model(LLMConfig(provider="ollama"))
    assert isinstance(ollama_llm, OllamaAPIChatModel)
    assert ollama_llm.base_url == "https://ollama.example.com"

    targets = factory.get_candidate_targets()
    assert targets[0] == ("groq", settings.orbit_default_model, False)
    assert targets[-1] == ("huggingface", "Qwen/Qwen2.5-72B-Instruct", True)


def test_huggingface_and_ollama_missing_config_errors() -> None:
    settings = Settings(_env_file=None, GROQ_API_KEY=None, HF_TOKEN=None)
    factory = LLMFactory(settings)

    assert factory.check_provider_readiness("huggingface")["configured"] is False
    assert factory.check_provider_readiness("ollama")["configured"] is False

    with pytest.raises(ProviderNotConfiguredError):
        factory.create_chat_model(LLMConfig(provider="huggingface"))

    with pytest.raises(ProviderNotConfiguredError):
        factory.create_chat_model(LLMConfig(provider="ollama"))
