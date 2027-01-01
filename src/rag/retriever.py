"""Online hybrid retrieval (pgvector + BM25 + RRF) and cross-encoder score calibration."""

from __future__ import annotations

import asyncio
import math
import os
import re
import threading
from dataclasses import dataclass
from typing import Any

import psycopg
from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings
from pgvector.psycopg import register_vector_async
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.rag.config import RAGConfig

load_dotenv()

_TOKEN_RE = re.compile(r"\w+")
_reranker_lock = threading.Lock()
_reranker_cache: dict[str, CrossEncoder] = {}


@dataclass(slots=True)
class RetrievedChunk:
    """Candidate chunk with retrieval and rerank scores."""

    chunk_id: str
    doc_path: str
    content: str
    rrf_score: float = 0.0
    calibrated_score: float = 0.0


def _tokenize(text: str) -> list[str]:
    """Tokenize text for BM25 scoring."""
    return _TOKEN_RE.findall(text.lower())


def _sigmoid(logit: float) -> float:
    """Map raw cross-encoder logit to [0.0, 1.0] without overflow."""
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def _get_reranker(model_name: str) -> CrossEncoder:
    """Lazily load and cache the cross-encoder model."""
    with _reranker_lock:
        model = _reranker_cache.get(model_name)
        if model is None:
            model = CrossEncoder(model_name)
            _reranker_cache[model_name] = model
        return model


def _rerank_sync(
    model_name: str,
    query: str,
    candidates: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Run cross-encoder inference synchronously (called via asyncio.to_thread)."""
    reranker = _get_reranker(model_name)
    pairs = [(query, c.content) for c in candidates]
    raw_scores = reranker.predict(pairs)
    for candidate, raw in zip(candidates, raw_scores, strict=True):
        candidate.calibrated_score = _sigmoid(float(raw))
    candidates.sort(key=lambda c: c.calibrated_score, reverse=True)
    return candidates


def _bm25_top_k(
    query: str,
    corpus_rows: list[tuple[str, str, str]],
    top_k: int,
) -> list[tuple[str, str, str]]:
    """Score all chunks with BM25Okapi and return the top-k matching rows."""
    if not corpus_rows:
        return []
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    tokenized_corpus = [_tokenize(content) for _, _, content in corpus_rows]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query_tokens)

    scored = [
        (float(score), row)
        for score, row in zip(scores, corpus_rows, strict=True)
        if score > 0.0
    ]
    if not scored:
        # Handle tiny corpora (e.g. <= 2 chunks) where BM25 IDF can be 0
        q_set = set(query_tokens)
        scored = [
            (float(len(q_set & set(doc_tokens))), row)
            for doc_tokens, row in zip(tokenized_corpus, corpus_rows, strict=True)
            if q_set & set(doc_tokens)
        ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in scored[:top_k]]


async def _fetch_candidates(
    conn: psycopg.AsyncConnection[Any],
    *,
    query: str,
    query_embedding: list[float],
    config: RAGConfig,
) -> list[RetrievedChunk]:
    """Run dense pgvector + BM25 queries and merge via Reciprocal Rank Fusion."""
    dense_sql = """
        SELECT id::text, doc_path, content
        FROM kb_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    corpus_sql = """
        SELECT id::text, doc_path, content
        FROM kb_chunks
    """

    async with conn.cursor() as cur:
        await cur.execute(dense_sql, (query_embedding, config.dense_top_k))
        dense_rows = await cur.fetchall()
        await cur.execute(corpus_sql)
        corpus_rows = await cur.fetchall()

    bm25_rows = _bm25_top_k(query, corpus_rows, config.lexical_top_k)

    by_id: dict[str, RetrievedChunk] = {}

    def _accumulate(rows: list[tuple[Any, ...]]) -> None:
        for rank, (chunk_id, doc_path, content) in enumerate(rows, start=1):
            chunk = by_id.get(chunk_id)
            if chunk is None:
                chunk = RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_path=doc_path,
                    content=content,
                )
                by_id[chunk_id] = chunk
            chunk.rrf_score += 1.0 / (config.rrf_k + rank)

    _accumulate(dense_rows)
    _accumulate(bm25_rows)

    merged = sorted(by_id.values(), key=lambda c: c.rrf_score, reverse=True)
    return merged[: config.rerank_top_n]


def format_grounded_context(chunks: list[RetrievedChunk]) -> str:
    """Format top reranked chunks with source path and calibrated score."""
    blocks = [
        f"[Source: {c.doc_path} | Confidence: {c.calibrated_score:.2f}]\n{c.content}"
        for c in chunks
    ]
    return "\n\n".join(blocks)


async def search_indexed_kb(
    query: str,
    config: RAGConfig | None = None,
) -> tuple[str, float]:
    """Hybrid search (pgvector + BM25 + RRF) with cross-encoder reranking and score calibration."""
    cfg = config or RAGConfig()
    clean_query = query.strip()
    if not clean_query:
        return "No matching troubleshooting articles found.", 0.0

    dsn = os.environ.get("ITSM_DB_DSN", "").strip()
    if not dsn:
        raise ValueError("ITSM_DB_DSN must be set to query the knowledge base.")

    embedder = MistralAIEmbeddings(model=cfg.embedding_model)
    query_embedding = await embedder.aembed_query(clean_query)

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        await register_vector_async(conn)
        candidates = await _fetch_candidates(
            conn,
            query=clean_query,
            query_embedding=query_embedding,
            config=cfg,
        )

    if not candidates:
        return "No matching troubleshooting articles found.", 0.0

    reranked = await asyncio.to_thread(
        _rerank_sync, cfg.reranker_model, clean_query, candidates
    )
    top_chunks = reranked[: cfg.final_top_k]
    top_score = top_chunks[0].calibrated_score
    return format_grounded_context(top_chunks), top_score
