"""Lazy singleton CPU embedding service using sentence-transformers/all-MiniLM-L6-v2."""

from threading import RLock

from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer, util

from backend.core.config import Settings, get_settings
from backend.core.logging import get_logger

logger = get_logger("rag_embeddings")

_EMBED_LOCK = RLock()
_LC_EMBEDDINGS_CACHE: dict[str, HuggingFaceEmbeddings] = {}
_ST_MODEL_CACHE: dict[str, SentenceTransformer] = {}


class EmbeddingService:
    """Provides lazy CPU embeddings and semantic similarity utilities."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model_name = self._settings.orbit_embedding_model

    @property
    def model_name(self) -> str:
        return self._model_name

    def get_langchain_embeddings(self) -> HuggingFaceEmbeddings:
        """Return a cached CPU HuggingFaceEmbeddings wrapper for ChromaDB."""
        with _EMBED_LOCK:
            cached = _LC_EMBEDDINGS_CACHE.get(self._model_name)
            if cached is not None:
                return cached

            logger.info("Loading HuggingFaceEmbeddings model=%s on CPU", self._model_name)
            instance = HuggingFaceEmbeddings(
                model=self._model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            _LC_EMBEDDINGS_CACHE[self._model_name] = instance
            return instance

    def get_sentence_transformer(self) -> SentenceTransformer:
        """Return a cached CPU SentenceTransformer instance, reusing HuggingFaceEmbeddings client if loaded."""
        with _EMBED_LOCK:
            cached = _ST_MODEL_CACHE.get(self._model_name)
            if cached is not None:
                return cached

            lc_cached = _LC_EMBEDDINGS_CACHE.get(self._model_name)
            if lc_cached is not None:
                inner = getattr(lc_cached, "_client", None) or getattr(
                    lc_cached, "client", None
                )
                if isinstance(inner, SentenceTransformer):
                    _ST_MODEL_CACHE[self._model_name] = inner
                    return inner

            logger.info("Loading SentenceTransformer model=%s on CPU", self._model_name)
            instance = SentenceTransformer(self._model_name, device="cpu")
            _ST_MODEL_CACHE[self._model_name] = instance
            return instance

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate L2-normalized dense vector embeddings for a batch of texts."""
        if not texts:
            return []
        st_model = self.get_sentence_transformer()
        vectors = st_model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Generate an L2-normalized embedding vector for a single query string."""
        st_model = self.get_sentence_transformer()
        vec = st_model.encode(query, normalize_embeddings=True)
        return vec.tolist()

    def semantic_search_texts(
        self,
        query: str,
        candidates: list[str],
        *,
        top_k: int = 3,
    ) -> list[tuple[int, str, float]]:
        """Rank in-memory candidate strings against a query by cosine similarity."""
        if not candidates:
            return []
        st_model = self.get_sentence_transformer()
        corpus_emb = st_model.encode(
            candidates, convert_to_tensor=True, normalize_embeddings=True
        )
        query_emb = st_model.encode(
            query, convert_to_tensor=True, normalize_embeddings=True
        )
        hits = util.semantic_search(query_emb, corpus_emb, top_k=min(top_k, len(candidates)))[0]
        return [
            (int(hit["corpus_id"]), candidates[int(hit["corpus_id"])], float(hit["score"]))
            for hit in hits
        ]
