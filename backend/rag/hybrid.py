"""Fast in-memory BM25 lexical search, Reciprocal Rank Fusion (RRF), and MMR diversity."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.rag.embeddings import EmbeddingService
    from backend.schemas.rag import RetrievedChunk

_LEXICAL_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")


def tokenize_lexical(text: str) -> list[str]:
    """Fast regex tokenizer preserving hyphenated codes (e.g. REQ-101, STARLIGHT-77)."""
    tokens = _LEXICAL_TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "-" in tok or "_" in tok:
            expanded.extend(part for part in re.split(r"[-_]", tok) if part)
    return expanded


def bm25_search(
    query: str,
    corpus: list[RetrievedChunk],
    *,
    top_k: int = 12,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[RetrievedChunk, float]]:
    """Score candidate chunks using BM25Okapi over tokenized chunk contents."""
    if not corpus:
        return []

    query_terms = tokenize_lexical(query)
    if not query_terms:
        return []

    docs_tokens = [tokenize_lexical(c.content) for c in corpus]
    n_docs = len(docs_tokens)
    avgdl = sum(len(d) for d in docs_tokens) / max(1, n_docs)

    doc_freqs: Counter[str] = Counter()
    term_freqs: list[Counter[str]] = []
    for d_toks in docs_tokens:
        tf = Counter(d_toks)
        term_freqs.append(tf)
        for term in tf:
            doc_freqs[term] += 1

    scored: list[tuple[RetrievedChunk, float]] = []
    for chunk, d_toks, tf in zip(corpus, docs_tokens, term_freqs, strict=True):
        dl = len(d_toks)
        if dl == 0:
            continue
        score = 0.0
        for q_term in query_terms:
            f = tf.get(q_term, 0)
            if f == 0:
                continue
            df = doc_freqs.get(q_term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / max(1e-9, avgdl)))
            score += idf * ((f * (k1 + 1.0)) / max(1e-9, denom))
        if score > 0.0:
            scored.append((chunk, round(score, 4)))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]


def rrf_fuse(
    dense_hits: list[RetrievedChunk],
    bm25_hits: list[tuple[RetrievedChunk, float]],
    *,
    k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[RetrievedChunk]:
    """Merge dense vector hits and BM25 lexical hits via Reciprocal Rank Fusion."""
    fused_scores: dict[str, float] = {}
    chunks_by_id: dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(dense_hits, start=1):
        cid = chunk.chunk_id or f"{chunk.doc_id}:{chunk.chunk_index}"
        chunks_by_id[cid] = chunk
        fused_scores[cid] = fused_scores.get(cid, 0.0) + dense_weight / (k + rank)

    for rank, (chunk, lex_score) in enumerate(bm25_hits, start=1):
        cid = chunk.chunk_id or f"{chunk.doc_id}:{chunk.chunk_index}"
        existing = chunks_by_id.get(cid)
        if existing is None:
            chunks_by_id[cid] = chunk.model_copy(
                update={"bm25_score": lex_score, "retrieval_mode": "hybrid"}
            )
        else:
            chunks_by_id[cid] = existing.model_copy(
                update={"bm25_score": lex_score, "retrieval_mode": "hybrid"}
            )
        fused_scores[cid] = fused_scores.get(cid, 0.0) + bm25_weight / (k + rank)

    ordered_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)
    return [chunks_by_id[cid] for cid in ordered_ids]


def apply_mmr(
    candidates: list[RetrievedChunk],
    *,
    embedding_service: EmbeddingService,
    top_k: int,
    lambda_mult: float = 0.75,
) -> list[RetrievedChunk]:
    """Select top_k diverse chunks balancing relevance rank and inter-chunk novelty."""
    if len(candidates) <= top_k or top_k <= 1:
        return candidates[:top_k]

    vectors = embedding_service.embed_texts([c.content for c in candidates])
    # Relevance proxy preserves incoming fused/reranked order smoothly in [0, 1]
    n = len(candidates)
    rel_scores = [
        c.rerank_score if c.rerank_score is not None else max(c.similarity_score, (n - i) / n)
        for i, c in enumerate(candidates)
    ]

    selected_indices: list[int] = [0]
    remaining = list(range(1, len(candidates)))

    while len(selected_indices) < top_k and remaining:
        best_idx = remaining[0]
        best_mmr = -1e9
        for cand_idx in remaining:
            c_vec = vectors[cand_idx]
            max_sim = max(
                sum(a * b for a, b in zip(c_vec, vectors[sel_idx], strict=True))
                for sel_idx in selected_indices
            )
            mmr_score = lambda_mult * rel_scores[cand_idx] - (1.0 - lambda_mult) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = cand_idx
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return [candidates[i] for i in selected_indices]
