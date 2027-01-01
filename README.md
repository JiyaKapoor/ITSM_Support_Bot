# ITSM_Support_Bot

## Production RAG Architecture (Markdown Knowledge Base)

This document defines the production Retrieval-Augmented Generation (RAG) architecture for the ITSM Support Agent. It replaces the `search_indexed_kb` stub in `src/agent/graph.py` with a hybrid, citation-grounded retrieval pipeline backed by PostgreSQL (`pgvector` + Full-Text Search).

---

### 1. Design Goals & Integration Contract

- **Single-Database Footprint:** Reuses the existing PostgreSQL instance (`ITSM_DB_DSN`) via `pgvector` and native `tsvector` FTS—no separate vector database service to deploy or secure.
- **Exact Graph Contract:** Implements `search_indexed_kb(query: str, service: str | None = None) -> tuple[str, float]`, returning:
  1. Formatted, source-cited context chunks for `troubleshoot_agent_node`.
  2. A calibrated `top_score` in `[0.0, 1.0]` aligned with the `0.60` escalation threshold (`top_score < 0.60` triggers `escalate_lacks_data` → HITL ticket creation).
- **Exact-Match + Semantic Recall:** Combines dense embeddings (paraphrased symptoms) with PostgreSQL lexical search (exact error codes like `E-992`, HTTP statuses, CLI flags, and service names).


---

### 2. High-Level Architecture

```text
  Offline / Incremental Ingestion                 Online Retrieval (Node 4: troubleshoot_agent)
  ───────────────────────────────                 ─────────────────────────────────────────────
  kb/**/*.md                                      clarity.clean_search_query (+ service_name)
      │                                                       │
      ▼                                                       ▼
  SHA-256 Diff vs kb_documents                    ┌───────────────────────┴───────────────────────┐
      │ (new/modified only)                       ▼                                               ▼
      ▼                                   Dense Vector Search (HNSW)                    Lexical FTS (GIN)
  Frontmatter + Header-Aware              pgvector cosine (<=>), top-20                 ts_rank_cd, top-20
  Markdown Chunking                               └───────────────────────┬───────────────────────┘
      │                                                                   ▼
      ▼                                                       Reciprocal Rank Fusion (RRF, k=60)
  Batch Embeddings (text-embedding-3-small)                               │ (top-15 candidates)
      │                                                                   ▼
      ▼                                                       Cross-Encoder Reranker (top-4)
  Transactional Upsert                                        + Score Calibration [0.0, 1.0]
  (kb_documents + kb_chunks)                                              │
                                                                          ▼
                                                              Cited Context + top_score
                                                                ├─ >= 0.60 → propose_solution
                                                                └─ <  0.60 → escalate_lacks_data
```

---

### 3. Markdown Ingestion & Chunking Pipeline

1. **Source & Frontmatter Parsing:**
   - Scans `kb/**/*.md` recursively.
   - Extracts optional YAML frontmatter (`title`, `service`, `category`, `tags`, `owner`, `last_updated`) and falls back to the top-level `# Heading` and relative directory path if omitted.
3. **Structure-Aware Chunking:**
   - **Pass 1 (Markdown Structure):** Split by `#`, `##`, `###` headers (`MarkdownHeaderTextSplitter`), preserving the full section breadcrumb (e.g., `VPN > Error 809 > Windows 11`) and keeping fenced code blocks intact.
   - **Pass 2 (Token Bound):** Sub-split sections exceeding `600` tokens using `RecursiveCharacterTextSplitter` with `80` tokens overlap so troubleshooting steps remain self-contained.
4. **Embedding Generation:**
   - Uses OpenAI `text-embedding-3-small` (`1536` dimensions) in batches with exponential-backoff retries.

---

### 4. PostgreSQL Schema (`pgvector` + `tsvector`)

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kb_documents (
    doc_path     TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    title        TEXT NOT NULL,
    service      TEXT,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS kb_chunks (
    id           UUID PRIMARY KEY,
    doc_path     TEXT NOT NULL REFERENCES kb_documents(doc_path) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    section_path TEXT NOT NULL,
    content      TEXT NOT NULL,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding    vector(1536) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (
                     to_tsvector('english', coalesce(section_path, '') || ' ' || content)
                 ) STORED,
    UNIQUE (doc_path, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_embedding
    ON kb_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_tsv
    ON kb_chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_metadata
    ON kb_chunks USING gin (metadata);
```

---

### 5. Online Hybrid Retrieval & Score Calibration

1. **Optional Service Pre-Filtering:**
   - When `ClaritySchema.service_name` is populated, filter candidates on `metadata->>'service' = :service` first; if fewer than `3` candidates match, automatically fall back to an unfiltered search so cross-service issues aren't missed.
2. **Dual Retrieval + Reciprocal Rank Fusion (RRF):**
   - **Dense Top-20:** Cosine similarity via `1 - (embedding <=> $1)`.
   - **Lexical Top-20:** `websearch_to_tsquery('english', $query)` ranked by `ts_rank_cd(tsv, query)`.
3. **Cross-Encoder Reranking & Threshold Calibration:**
   - Rerank the top `20` candidates with a cross-encoder (e.g., `BAAI/bge-reranker-base` or configurable reranker) and keep the top `4` chunks.
   - Map the top reranker logit through a sigmoid (`[0.0, 1.0]`) so `top_score` is directly comparable to `graph.py`'s `0.60` confidence gate.
4. **Grounded Output Format:**
   - Each returned chunk is formatted with its source and score:
     ```text
     [Source: kb/vpn/error_809.md > Windows 11 Fix | Confidence: 0.87]
     <chunk content>
     ```
   - Enables `troubleshoot_agent_node` to cite exact runbooks and avoid hallucination.

---

### 6. Production Operations, Resilience & Evaluation

- **Connection Pooling & Timeouts:** Shared `psycopg_pool.AsyncConnectionPool` with statement timeouts (`2s`) and query-embedding timeouts (`5s`).
- **Fail-Safe Degradation:** If PostgreSQL or the embedding/reranker call fails, `search_indexed_kb` logs the error and returns `("Knowledge base temporarily unavailable.", 0.0)`, allowing `troubleshoot_agent` to safely route to HITL ticket creation rather than crashing the turn.
- **Observability:** Structured logs (and LangSmith span metadata) record `query`, `service_filter`, `dense_hits`, `fts_hits`, `top_score`, `latency_ms`, and `sources`.
- **Offline Evaluation:** Maintain a golden test set of `(query, expected_doc_path, should_escalate)` pairs covering paraphrased issues, exact error codes, and out-of-scope questions to validate `Recall@4`, `MRR`, and `0.60` threshold precision/recall.

---

### 7. Planned Module Layout

```text
kb/                        # Markdown knowledge base articles (organized by service/topic)
src/
  rag/
    __init__.py
    config.py              # Chunk sizes, top-k, RRF k, confidence threshold, model names
    schema.sql             # pgvector + tsvector DDL
    ingest.py              # CLI & async incremental Markdown ingestion pipeline
    retriever.py           # Hybrid search (pgvector + FTS + RRF) + reranker + pool
```
