"""Thread-safe lazy singleton loader for local CPU Hugging Face pipelines."""

from threading import RLock
from typing import Any

from transformers import Pipeline, pipeline

from backend.core.logging import get_logger

logger = get_logger("hf_pipelines")

_PIPELINE_LOCK = RLock()
_PIPELINE_CACHE: dict[tuple[str, str], Pipeline] = {}


def get_hf_pipeline(
    task: str,
    model_name: str,
    *,
    hf_token: str | None = None,
) -> Pipeline:
    """Return a cached CPU Hugging Face pipeline for (task, model_name)."""
    key = (task, model_name)
    with _PIPELINE_LOCK:
        cached = _PIPELINE_CACHE.get(key)
        if cached is not None:
            return cached

        logger.info(
            "Loading Hugging Face pipeline task=%s model=%s on CPU",
            task,
            model_name,
        )
        kwargs: dict[str, Any] = {
            "task": task,
            "model": model_name,
            "device": -1,
        }
        if hf_token:
            kwargs["token"] = hf_token

        loaded = pipeline(**kwargs)
        _PIPELINE_CACHE[key] = loaded
        return loaded
