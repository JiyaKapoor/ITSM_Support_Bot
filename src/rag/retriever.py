"""Online hybrid retrieval (pgvector + BM25 + RRF) and cross-encoder score calibration."""

from __future__ import annotations

import asyncio
import os
import re
import threading
from dataclasses import dataclass
from typing import Any

import psycopg
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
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
    content: str
    rrf_score: float = 0.0
    calibrated_score: float = 0.0


def _tokenize(text: str) -> list[str]:
    """Tokenize text for BM25 scoring."""
    return _TOKEN_RE.findall(text.lower())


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
        # CrossEncoder.predict() already applies Sigmoid for num_labels == 1
        candidate.calibrated_score = max(0.0, min(1.0, float(raw)))
    candidates.sort(key=lambda c: c.calibrated_score, reverse=True)
    return candidates


def _bm25_top_k(
    query: str,
    corpus_rows: list[tuple[str, str]],
    top_k: int,
) -> list[tuple[str, str]]:
    """Score all chunks with BM25Okapi and return the top-k matching rows."""
    if not corpus_rows:
        return []
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    tokenized_corpus = [_tokenize(content) for _, content in corpus_rows]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query_tokens)

    scored = [
        (float(score), row)
        for score, row in zip(scores, corpus_rows, strict=True)
        if score > 0.0
    ]
    if not scored:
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
        SELECT id::text, content
        FROM kb_chunks_gemini
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    corpus_sql = """
        SELECT id::text, content
        FROM kb_chunks_gemini
    """

    async with conn.cursor() as cur:
        await cur.execute(dense_sql, (query_embedding, config.dense_top_k))
        dense_rows = await cur.fetchall()
        await cur.execute(corpus_sql)
        corpus_rows = await cur.fetchall()

    bm25_rows = _bm25_top_k(query, corpus_rows, config.lexical_top_k)

    by_id: dict[str, RetrievedChunk] = {}

    def _accumulate(rows: list[tuple[Any, ...]]) -> None:
        for rank, (chunk_id, content) in enumerate(rows, start=1):
            chunk = by_id.get(chunk_id)
            if chunk is None:
                chunk = RetrievedChunk(
                    chunk_id=chunk_id,
                    content=content,
                )
                by_id[chunk_id] = chunk
            chunk.rrf_score += 1.0 / (config.rrf_k + rank)

    _accumulate(dense_rows)
    _accumulate(bm25_rows)

    merged = sorted(by_id.values(), key=lambda c: c.rrf_score, reverse=True)
    return merged[: config.rerank_top_n]


def format_grounded_context(chunks: list[RetrievedChunk]) -> str:
    """Format top reranked chunks with chunk ID and calibrated score."""
    blocks = [
        f"[Chunk: {c.chunk_id} | Confidence: {c.calibrated_score:.2f}]\n{c.content}"
        for c in chunks
    ]
    return "\n\n".join(blocks)


async def retrieve_chunks(
    query: str,
    config: RAGConfig | None = None,
) -> tuple[list[RetrievedChunk], float]:
    """Run hybrid search (pgvector + BM25) + reranking and return (top_chunks, top_score)."""
    cfg = config or RAGConfig()
    clean_query = query.strip()
    if not clean_query:
        return [], 0.0

    dsn = (os.environ.get("RAG_DB_DSN") or os.environ.get("ITSM_DB_DSN") or "").strip()
    if not dsn:
        raise ValueError("RAG_DB_DSN must be set to query the knowledge base.")

    embedder = GoogleGenerativeAIEmbeddings(
        model=cfg.embedding_model,
        output_dimensionality=cfg.embedding_dim,
    )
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
        return [], 0.0

    reranked = await asyncio.to_thread(
        _rerank_sync, cfg.reranker_model, clean_query, candidates
    )
    top_chunks = reranked[: cfg.final_top_k]
    return top_chunks, top_chunks[0].calibrated_score


async def search_indexed_kb(
    query: str,
    config: RAGConfig | None = None,
) -> tuple[str, float]:
    """Hybrid search (pgvector + BM25) with cross-encoder reranking."""
    top_chunks, top_score = await retrieve_chunks(query, config=config)
    if not top_chunks:
        return "No matching troubleshooting articles found.", 0.0
    return format_grounded_context(top_chunks), top_score


if __name__ == "__main__":
    import selectors
    import sys

    query_text = " ".join(sys.argv[1:]).strip() or "Teams error 0xCAA82EE7"
    if sys.platform == "win32":
        context, score = asyncio.run(
            search_indexed_kb(query_text),
            loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
        )
    else:
        context, score = asyncio.run(search_indexed_kb(query_text))
    print(f"Top confidence: {score:.4f}\n")
    print(context)
