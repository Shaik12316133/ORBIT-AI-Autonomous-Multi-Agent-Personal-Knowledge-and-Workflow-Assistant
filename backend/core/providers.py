"""Remote open-source LLM provider wrappers (Hugging Face Inference & Ollama HTTP API)."""

import json
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import httpx
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from pydantic import SecretStr

from backend.core.config import Settings
from backend.core.exceptions import ProviderNotConfiguredError
from backend.core.logging import get_logger

if TYPE_CHECKING:
    from backend.core.llm_factory import LLMConfig

logger = get_logger("providers")


def _lc_role_to_ollama(msg: BaseMessage) -> str:
    msg_type = msg.type.lower()
    if msg_type in {"human", "user"}:
        return "user"
    if msg_type in {"ai", "assistant"}:
        return "assistant"
    if msg_type == "system":
        return "system"
    return "user"


class OllamaAPIChatModel(BaseChatModel):
    """Lightweight LangChain BaseChatModel wrapping a remote Ollama /api/chat HTTP API."""

    base_url: str
    model: str
    temperature: float = 0.3
    max_tokens: int = 2048
    timeout_seconds: float = 60.0
    api_key: SecretStr | None = None

    @property
    def _llm_type(self) -> str:
        return "ollama_http_api"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            token = self.api_key.get_secret_value().strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    def _build_payload(
        self, messages: list[BaseMessage], *, stream: bool
    ) -> dict[str, Any]:
        formatted_messages = [
            {
                "role": _lc_role_to_ollama(m),
                "content": m.content if isinstance(m.content, str) else str(m.content),
            }
            for m in messages
        ]
        return {
            "model": self.model,
            "messages": formatted_messages,
            "stream": stream,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        url = f"{self.base_url.rstrip('/')}/api/chat"
        payload = self._build_payload(messages, stream=False)
        if stop:
            payload["options"]["stop"] = stop

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, json=payload, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()

        content = str(data.get("message", {}).get("content", ""))
        prompt_tokens = int(data.get("prompt_eval_count", 0) or 0)
        output_tokens = int(data.get("eval_count", 0) or 0)
        ai_msg = AIMessage(
            content=content,
            usage_metadata={
                "input_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "total_tokens": prompt_tokens + output_tokens,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        url = f"{self.base_url.rstrip('/')}/api/chat"
        payload = self._build_payload(messages, stream=True)
        if stop:
            payload["options"]["stop"] = stop

        with httpx.Client(timeout=self.timeout_seconds) as client:
            with client.stream("POST", url, json=payload, headers=self._headers()) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    delta = str(data.get("message", {}).get("content", ""))
                    if delta:
                        chunk = ChatGenerationChunk(message=AIMessageChunk(content=delta))
                        if run_manager:
                            run_manager.on_llm_new_token(delta)
                        yield chunk


def build_huggingface_chat_model(
    config: "LLMConfig", settings: Settings
) -> BaseChatModel:
    """Instantiate a remote ChatHuggingFace wrapper backed by HuggingFaceEndpoint."""
    token = settings.hf_token.get_secret_value().strip() if settings.hf_token else ""
    endpoint_url = (settings.orbit_hf_endpoint_url or "").strip() or None
    if not token and not endpoint_url:
        raise ProviderNotConfiguredError(
            "huggingface",
            "HF_TOKEN or ORBIT_HF_ENDPOINT_URL is required for remote Hugging Face inference.",
        )

    model_name = config.model or settings.orbit_hf_default_model
    temperature = (
        config.temperature
        if config.temperature is not None
        else settings.orbit_default_temperature
    )
    # HuggingFace text-generation requires strictly positive temperature when sampling
    effective_temp = max(0.01, float(temperature))
    max_tokens = (
        config.max_tokens
        if config.max_tokens is not None
        else settings.orbit_default_max_tokens
    )
    timeout = int(
        config.timeout_seconds
        if config.timeout_seconds is not None
        else settings.orbit_request_timeout_seconds
    )

    logger.debug(
        "Creating ChatHuggingFace model=%s endpoint_url=%s max_new_tokens=%s",
        model_name,
        bool(endpoint_url),
        max_tokens,
    )

    endpoint_kwargs: dict[str, Any] = {
        "max_new_tokens": max_tokens,
        "temperature": effective_temp,
        "timeout": timeout,
        "streaming": config.streaming,
        "huggingfacehub_api_token": token or None,
    }
    if endpoint_url:
        endpoint_kwargs["endpoint_url"] = endpoint_url
    else:
        endpoint_kwargs["repo_id"] = model_name

    endpoint = HuggingFaceEndpoint(**endpoint_kwargs)
    return ChatHuggingFace(
        llm=endpoint,
        model_id=model_name,
        temperature=effective_temp,
        max_tokens=max_tokens,
        streaming=config.streaming,
    )


def check_huggingface_readiness(settings: Settings) -> tuple[bool, str]:
    """Check whether HF_TOKEN or a custom HF Endpoint URL is configured."""
    if settings.hf_token and settings.hf_token.get_secret_value().strip():
        return True, f"HF_TOKEN configured (default model: {settings.orbit_hf_default_model})"
    if settings.orbit_hf_endpoint_url and settings.orbit_hf_endpoint_url.strip():
        return True, "ORBIT_HF_ENDPOINT_URL configured"
    return False, "HF_TOKEN and ORBIT_HF_ENDPOINT_URL are missing"


def build_ollama_chat_model(
    config: "LLMConfig", settings: Settings
) -> BaseChatModel:
    """Instantiate an OllamaAPIChatModel pointing to a remote Ollama HTTP server."""
    base_url = (settings.orbit_ollama_base_url or "").strip()
    if not base_url:
        raise ProviderNotConfiguredError(
            "ollama",
            "ORBIT_OLLAMA_BASE_URL is not configured (set remote Ollama endpoint URL).",
        )

    model_name = config.model or settings.orbit_ollama_default_model
    temperature = (
        config.temperature
        if config.temperature is not None
        else settings.orbit_default_temperature
    )
    max_tokens = (
        config.max_tokens
        if config.max_tokens is not None
        else settings.orbit_default_max_tokens
    )
    timeout = (
        config.timeout_seconds
        if config.timeout_seconds is not None
        else settings.orbit_request_timeout_seconds
    )

    logger.debug(
        "Creating OllamaAPIChatModel base_url=%s model=%s",
        base_url,
        model_name,
    )
    return OllamaAPIChatModel(
        base_url=base_url,
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout,
        api_key=settings.orbit_ollama_api_key,
    )


def check_ollama_readiness(settings: Settings) -> tuple[bool, str]:
    """Check whether a remote Ollama endpoint URL is configured."""
    if settings.orbit_ollama_base_url and settings.orbit_ollama_base_url.strip():
        return True, f"ORBIT_OLLAMA_BASE_URL configured (default model: {settings.orbit_ollama_default_model})"
    return False, "ORBIT_OLLAMA_BASE_URL is not set"
