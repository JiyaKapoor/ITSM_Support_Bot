"""Configuration for Markdown KB ingestion and hybrid RAG retrieval."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RAGConfig:
    """Centralized settings for the PostgreSQL + pgvector + BM25 Markdown RAG pipeline."""

    kb_dir: Path = Path(os.environ.get("RAG_KB_DIR", "kb"))
    embedding_model: str = os.environ.get("RAG_EMBEDDING_MODEL", "models/gemini-embedding-001")
    embedding_dim: int = 768
    embedding_batch_size: int = 64

    chunk_size_tokens: int = 600
    chunk_overlap_tokens: int = 80

    dense_top_k: int = 20
    lexical_top_k: int = 20
    rrf_k: int = 60

    reranker_model: str = os.environ.get("RAG_RERANKER_MODEL", "BAAI/bge-reranker-base")
    rerank_top_n: int = 20
    final_top_k: int = 4
    confidence_threshold: float = 0.60
