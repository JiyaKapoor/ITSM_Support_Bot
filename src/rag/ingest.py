import argparse
import os
import re
import uuid
from pathlib import Path

import yaml
from dotenv import load_dotenv
import psycopg
from langchain_google_genai import GoogleGenerativeAIEmbeddings

KB_DIR = Path(os.environ.get("RAG_KB_DIR", r"C:\Users\Jiya123\Downloads\ITSM_KB\kb"))
BATCH = 16
UPSERT = """
INSERT INTO kb_chunks_gemini (id, content, embedding)
VALUES (%s, %s, %s::vector)
ON CONFLICT (id) DO UPDATE
SET content = EXCLUDED.content, embedding = EXCLUDED.embedding
"""


_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def load_docs(kb_dir: Path = KB_DIR) -> list[tuple[uuid.UUID, str]]:
    docs = []
    for path in sorted(kb_dir.rglob("*.md")):
        raw = path.read_text(encoding="utf-8-sig")
        match = _FRONTMATTER_RE.match(raw)
        if match:
            meta = yaml.safe_load(match.group(1)) or {}
            body = raw[match.end() :]
        else:
            meta = {}
            body = raw
        if not isinstance(meta, dict):
            meta = {}

        rel = path.relative_to(kb_dir)
        service = str(meta.get("service") or (rel.parts[0] if len(rel.parts) > 1 else "general"))
        h1_match = _H1_RE.search(body)
        title = str(
            meta.get("title")
            or (h1_match.group(1).strip() if h1_match else path.stem.replace("_", " ").replace("-", " ").title())
        )
        doc_id = uuid.uuid5(uuid.NAMESPACE_URL, rel.as_posix())
        content = f"{service} > {title}\n\n{body.strip()}"
        docs.append((doc_id, content))
    return docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--kb-dir", type=Path, default=None)
    args = parser.parse_args()

    load_dotenv()
    kb_dir = args.kb_dir or Path(os.environ.get("RAG_KB_DIR", str(KB_DIR)))
    docs = load_docs(kb_dir)
    if not docs:
        raise SystemExit(f"No documents found in {kb_dir.resolve()}. Nothing changed.")
    print(f"Loaded {len(docs)} documents")
    if args.dry_run:
        print(docs[0][1])
        return


    embedder = GoogleGenerativeAIEmbeddings(
        model=os.environ.get("RAG_EMBEDDING_MODEL", "models/gemini-embedding-001"),
        output_dimensionality=768,
    )
    vectors = []   
    vectors += embedder.embed_documents([c for _, c in docs])
    if len(vectors) != len(docs) or any(len(v) != 768 for v in vectors):
        raise SystemExit("Embedding failed: wrong count or size. Nothing changed.")

    # one transaction: all or nothing
    with psycopg.connect(os.environ["RAG_DB_DSN"]) as conn, conn.cursor() as cur:
        for (doc_id, content), vector in zip(docs, vectors):
            cur.execute(UPSERT, (doc_id, content, str(vector)))
        cur.execute("DELETE FROM kb_chunks_gemini WHERE NOT (id = ANY(%s))", ([d for d, _ in docs],))
        removed = cur.rowcount
    print(f"Upserted {len(docs)}, removed {removed}")


if __name__ == "__main__":
    main()