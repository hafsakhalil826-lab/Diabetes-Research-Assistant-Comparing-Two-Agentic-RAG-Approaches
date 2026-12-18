"""embed_chunks.py - data/processed/chunks.jsonl  ->  data/embeddings/vector_store.json

Run this once (and again whenever you add papers or change CHUNK_SIZE):
    python src/embed_chunks.py
"""
import json

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

import settings
from ingest import build_chunks

BATCH = 256


def embeddings():
    return OllamaEmbeddings(model=settings.EMBED_MODEL)


def get_vector_store() -> InMemoryVectorStore:
    """Load the saved vector store (used by the agent at question time)."""
    if not settings.VECTOR_STORE_FILE.exists():
        raise FileNotFoundError(
            f"{settings.VECTOR_STORE_FILE} not found. Build it first: python src/embed_chunks.py"
        )
    return InMemoryVectorStore.load(str(settings.VECTOR_STORE_FILE), embeddings())


def build_vector_store():
    build_chunks()
    with open(settings.CHUNKS_FILE, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    store = InMemoryVectorStore(embeddings())
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        store.add_documents(
            [Document(page_content=c["text"], metadata={"title": c["title"], "page": c["page"]})
             for c in batch],
            ids=[str(c["id"]) for c in batch],
        )
        print(f"  embedded {min(start + BATCH, len(chunks))}/{len(chunks)}", flush=True)

    settings.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    store.dump(str(settings.VECTOR_STORE_FILE))
    print(f"Saved vector store to {settings.VECTOR_STORE_FILE}")


if __name__ == "__main__":
    build_vector_store()
