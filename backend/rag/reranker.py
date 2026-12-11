"""CPU-friendly CrossEncoder reranker for precision boosting in RAG."""

import math
from threading import RLock

from sentence_transformers import CrossEncoder

from backend.core.config import Settings, get_settings
from backend.core.logging import get_logger
from backend.schemas.rag import RetrievedChunk

logger = get_logger("rag_reranker")

_RERANKER_LOCK = RLock()
_CROSS_ENCODER_CACHE: dict[str, CrossEncoder] = {}


def _get_cross_encoder(model_name: str) -> CrossEncoder:
    with _RERANKER_LOCK:
        cached = _CROSS_ENCODER_CACHE.get(model_name)
        if cached is not None:
            return cached
        logger.info("Loading CrossEncoder model=%s on CPU", model_name)
        loaded = CrossEncoder(model_name, device="cpu")
        _CROSS_ENCODER_CACHE[model_name] = loaded
        return loaded


class CrossEncoderReranker:
    """Reranks fused retrieval candidates with a fast MiniLM cross-encoder."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model_name = self._settings.orbit_rag_reranker_model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Score (query, content) pairs and return candidates ordered by rerank_score."""
        if not candidates:
            return []
        if len(candidates) == 1:
            model = _get_cross_encoder(self._model_name)
            logit = float(model.predict([(query, candidates[0].content)])[0])
            prob = round(1.0 / (1.0 + math.exp(-logit)), 4)
            return [
                candidates[0].model_copy(
                    update={"rerank_score": prob, "retrieval_mode": "hybrid_reranked"}
                )
            ]

        model = _get_cross_encoder(self._model_name)
        pairs = [(query, c.content) for c in candidates]
        raw_logits = model.predict(pairs)

        scored: list[RetrievedChunk] = []
        for chunk, logit in zip(candidates, raw_logits, strict=True):
            # Sigmoid converts unbounded MS-MARCO logits into [0, 1] probability-like score
            prob = round(1.0 / (1.0 + math.exp(-float(logit))), 4)
            scored.append(
                chunk.model_copy(
                    update={
                        "rerank_score": prob,
                        "retrieval_mode": "hybrid_reranked",
                    }
                )
            )

        scored.sort(
            key=lambda c: (c.rerank_score or 0.0, c.similarity_score),
            reverse=True,
        )
        return scored
