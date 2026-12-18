"""settings.py - every path, model name and number the project uses, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"                       # your research papers (PDF / .txt)
PROCESSED_DIR = ROOT / "data" / "processed"           # chunks.jsonl is written here
EMBEDDINGS_DIR = ROOT / "data" / "embeddings"         # the saved vector store
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
VECTOR_STORE_FILE = EMBEDDINGS_DIR / "vector_store.json"

CHAT_MODEL = "qwen3:8b"            # Ollama model that writes answers (qwen3:8b = slower, stronger)
EMBED_MODEL = "nomic-embed-text"   # Ollama model that makes embeddings

# Prompt caching: Ollama reuses its work on the unchanged start of a prompt while the model stays
# loaded. Every model call must use the same NUM_CTX, because changing it reloads the model.
NUM_CTX = 8192         # context size in tokens, shared by both agents, the guardrails and the evals
KEEP_ALIVE = "1h"      # keep the model in memory this long after the last call

CHUNK_SIZE = 800       # characters per chunk (about a paragraph)
CHUNK_OVERLAP = 100    # characters shared between neighbouring chunks
TOP_K = 4              # how many chunks to retrieve per question
