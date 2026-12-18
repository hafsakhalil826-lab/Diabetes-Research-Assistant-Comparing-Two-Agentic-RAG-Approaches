"""ingest.py - data/raw  ->  data/processed/chunks.jsonl

Reads every PDF / .txt paper, cleans the text, splits it into chunks and saves
one JSON line per chunk: {"id", "title", "page", "text"}.
"""
import json

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import settings


def clean(text: str) -> str:
    return " ".join(text.split())  # collapse line breaks and repeated spaces


def load_pages():
    """Yield (title, page_number, text) for every page of every paper."""
    for path in sorted(settings.RAW_DIR.iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            for i, page in enumerate(PdfReader(path).pages, start=1):
                text = clean(page.extract_text() or "")
                if text:
                    yield path.stem, i, text
        elif suffix in {".txt", ".md"}:
            text = clean(path.read_text(encoding="utf-8", errors="ignore"))
            if text:
                yield path.stem, 1, text


def build_chunks() -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP
    )
    chunks = []
    for title, page, text in load_pages():
        for piece in splitter.split_text(text):
            chunks.append({"id": len(chunks), "title": title, "page": page, "text": piece})

    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(settings.CHUNKS_FILE, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} chunks to {settings.CHUNKS_FILE}")
    return chunks


if __name__ == "__main__":
    build_chunks()
