"""Incremental Markdown KB ingestion pipeline into PostgreSQL (pgvector) using Mistral embeddings."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
import yaml
from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pgvector.psycopg import register_vector_async

from src.rag.config import RAGConfig

logger = logging.getLogger(__name__)

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]


@dataclass(frozen=True, slots=True)
class PreparedChunk:
    """A single chunk ready for embedding and DB persistence."""

    chunk_index: int
    content: str


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Parsed Markdown document with title and chunks."""

    doc_path: str
    content_hash: str
    title: str
    chunks: list[PreparedChunk]


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Strip optional YAML frontmatter and return (frontmatter_dict, markdown_body)."""
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text
    loaded = yaml.safe_load(match.group(1)) or {}
    if not isinstance(loaded, dict):
        loaded = {}
    return loaded, raw_text[match.end() :]


def _infer_title(frontmatter: dict[str, Any], body: str, rel_path: Path) -> str:
    if isinstance(frontmatter.get("title"), str) and frontmatter["title"].strip():
        return frontmatter["title"].strip()
    h1_match = _H1_RE.search(body)
    if h1_match:
        return h1_match.group(1).strip()
    return rel_path.stem.replace("_", " ").replace("-", " ").title()


def chunk_markdown(
    *,
    raw_text: str,
    rel_path: Path,
    config: RAGConfig,
) -> ParsedDocument:
    """Perform two-pass header-aware + size-bounded chunking on a Markdown file."""
    content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    frontmatter, body = parse_frontmatter(raw_text)
    title = _infer_title(frontmatter, body, rel_path)
    doc_path = rel_path.as_posix()

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size_tokens * 4,
        chunk_overlap=config.chunk_overlap_tokens * 4,
    )

    sections = header_splitter.split_text(body) or []
    prepared: list[PreparedChunk] = []
    chunk_idx = 0
    for section in sections:
        for sub_doc in text_splitter.create_documents([section.page_content]):
            text = sub_doc.page_content.strip()
            if not text:
                continue
            prepared.append(PreparedChunk(chunk_index=chunk_idx, content=text))
            chunk_idx += 1

    return ParsedDocument(
        doc_path=doc_path,
        content_hash=content_hash,
        title=title,
        chunks=prepared,
    )


async def _embed_batch_with_retry(
    embedder: MistralAIEmbeddings,
    texts: list[str],
    max_attempts: int = 4,
) -> list[list[float]]:
    """Generate Mistral embeddings for a batch of texts with exponential backoff."""
    delay = 1.0
    for attempt in range(1, max_attempts + 1):
        try:
            return await embedder.aembed_documents(texts)
        except Exception as exc:  # noqa: BLE001
            if attempt == max_attempts:
                raise
            logger.warning(
                "Mistral embedding batch failed (attempt %d/%d): %s; retrying in %.1fs",
                attempt,
                max_attempts,
                exc,
                delay,
            )
            await asyncio.sleep(delay)
            delay *= 2.0
    raise RuntimeError("Unreachable embedding retry loop")


async def embed_texts(
    embedder: MistralAIEmbeddings,
    texts: list[str],
    config: RAGConfig,
) -> list[list[float]]:
    """Embed texts in configured batch sizes."""
    if not texts:
        return []
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), config.embedding_batch_size):
        batch = texts[start : start + config.embedding_batch_size]
        embeddings.extend(await _embed_batch_with_retry(embedder, batch))
    return embeddings


async def ensure_schema(conn: psycopg.AsyncConnection[Any]) -> None:
    """Apply PostgreSQL pgvector schema idempotently."""
    schema_path = Path(__file__).with_name("schema.sql")
    ddl = schema_path.read_text(encoding="utf-8")
    await conn.execute(ddl)
    await register_vector_async(conn)


async def ingest_directory(
    dsn: str,
    config: RAGConfig | None = None,
) -> dict[str, int]:
    """Incrementally ingest all Markdown files under config.kb_dir into PostgreSQL."""
    cfg = config or RAGConfig()
    if not cfg.kb_dir.exists():
        raise FileNotFoundError(f"KB directory not found: {cfg.kb_dir.resolve()}")

    md_files = sorted(cfg.kb_dir.rglob("*.md"))
    embedder = MistralAIEmbeddings(model=cfg.embedding_model)
    stats = {"processed": 0, "skipped": 0, "deleted": 0, "chunks_written": 0}

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        await ensure_schema(conn)

        async with conn.cursor() as cur:
            await cur.execute("SELECT doc_path, content_hash FROM kb_documents")
            existing_hashes = {row[0]: row[1] for row in await cur.fetchall()}

        seen_paths: set[str] = set()
        for md_path in md_files:
            rel_path = md_path.relative_to(cfg.kb_dir)
            doc_key = rel_path.as_posix()
            seen_paths.add(doc_key)

            raw_text = md_path.read_text(encoding="utf-8")
            parsed = chunk_markdown(raw_text=raw_text, rel_path=rel_path, config=cfg)

            if existing_hashes.get(doc_key) == parsed.content_hash:
                stats["skipped"] += 1
                continue

            embeddings = await embed_texts(
                embedder,
                [c.content for c in parsed.chunks],
                cfg,
            )

            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO kb_documents (doc_path, content_hash, title, updated_at)
                        VALUES (%s, %s, %s, NOW())
                        ON CONFLICT (doc_path) DO UPDATE SET
                            content_hash = EXCLUDED.content_hash,
                            title = EXCLUDED.title,
                            updated_at = NOW()
                        """,
                        (parsed.doc_path, parsed.content_hash, parsed.title),
                    )
                    await cur.execute(
                        "DELETE FROM kb_chunks WHERE doc_path = %s",
                        (parsed.doc_path,),
                    )
                    for chunk, vec in zip(parsed.chunks, embeddings, strict=True):
                        await cur.execute(
                            """
                            INSERT INTO kb_chunks (id, doc_path, chunk_index, content, embedding)
                            VALUES (%s, %s, %s, %s, %s)
                            """,
                            (uuid.uuid4(), parsed.doc_path, chunk.chunk_index, chunk.content, vec),
                        )

            stats["processed"] += 1
            stats["chunks_written"] += len(parsed.chunks)

        stale_paths = set(existing_hashes) - seen_paths
        if stale_paths:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM kb_documents WHERE doc_path = ANY(%s)",
                        (list(stale_paths),),
                    )
            stats["deleted"] = len(stale_paths)

    return stats


def main() -> None:
    """CLI entrypoint for Markdown KB ingestion."""
    import os

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dsn = os.environ.get("ITSM_DB_DSN", "").strip()
    if not dsn:
        raise SystemExit("ITSM_DB_DSN must be set in environment or .env")
    stats = asyncio.run(ingest_directory(dsn))
    print(f"KB ingestion complete: {stats}")


if __name__ == "__main__":
    main()
