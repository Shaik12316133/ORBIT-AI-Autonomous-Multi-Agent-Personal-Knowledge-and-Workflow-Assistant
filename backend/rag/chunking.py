"""Fast embedding-model-aligned chunking using HuggingFace BertTokenizerFast (no tiktoken)."""

import hashlib
from threading import RLock

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from backend.core.exceptions import DocumentIngestionError
from backend.core.logging import get_logger

logger = get_logger("rag_chunking")

_TOKENIZER_LOCK = RLock()
_TOKENIZER_CACHE: dict[str, PreTrainedTokenizerBase] = {}


def get_fast_chunking_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """Load and cache the fast Rust-backed HuggingFace tokenizer matching the embedder."""
    with _TOKENIZER_LOCK:
        cached = _TOKENIZER_CACHE.get(model_name)
        if cached is not None:
            return cached

        logger.info("Loading fast HuggingFace chunking tokenizer for %s", model_name)
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        # Allow measuring arbitrary pre-split page lengths without spurious max-length warnings
        tok.model_max_length = 1_000_000
        _TOKENIZER_CACHE[model_name] = tok
        return tok


class DocumentChunker:
    """Splits page-level Documents into overlapping chunks aligned to the embedder's tokenizer."""

    def __init__(
        self,
        chunk_size: int = 220,
        chunk_overlap: int = 32,
        tokenizer_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        if chunk_size < 50:
            raise DocumentIngestionError("chunk_size must be at least 50 tokens.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise DocumentIngestionError(
                f"chunk_overlap ({chunk_overlap}) must be >= 0 and < chunk_size ({chunk_size})."
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer_model = tokenizer_model

        tokenizer = get_fast_chunking_tokenizer(tokenizer_model)
        self._splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split_documents(self, docs: list[Document]) -> tuple[list[Document], list[str]]:
        """Split documents and generate stable chunk IDs incorporating doc_id, page, and index."""
        raw_chunks = self._splitter.split_documents(docs)
        if not raw_chunks:
            raise DocumentIngestionError("Chunking produced zero chunks.")

        enriched: list[Document] = []
        ids: list[str] = []

        for idx, chunk in enumerate(raw_chunks):
            meta = dict(chunk.metadata)
            doc_id = str(meta.get("doc_id", "doc_unknown"))
            page = int(meta.get("page", 1))
            content_hash = hashlib.sha256(
                chunk.page_content.encode("utf-8")
            ).hexdigest()[:10]
            chunk_id = f"{doc_id}:p{page}:c{idx}:{content_hash}"

            meta["chunk_id"] = chunk_id
            meta["chunk_index"] = idx
            meta["char_count"] = len(chunk.page_content)

            enriched.append(Document(page_content=chunk.page_content, metadata=meta))
            ids.append(chunk_id)

        return enriched, ids
