CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kb_chunks_gemini (
    id           UUID PRIMARY KEY,
    content      TEXT NOT NULL,
    embedding    vector(768) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_gemini_embedding
    ON kb_chunks_gemini USING hnsw (embedding vector_cosine_ops);
