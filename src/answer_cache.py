"""answer_cache.py - reuse a finished answer when the same question is asked again (app only).

Saved in results/answer_cache.json. An answer is reused only if the question, the agent, the
code, the settings and the paper index are all unchanged, so an edit can't show an outdated answer.
compare.py doesn't use this, so its timings are always real.
"""
import hashlib
import json

import settings

CACHE_FILE = settings.ROOT / "results" / "answer_cache.json"
CODE_FILES = ["settings.py", "guardrails.py", "evals.py", "embed_chunks.py", "graph_agent.py", "maf_agent.py"]


def _fingerprint() -> str:
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update((settings.ROOT / "src" / name).read_bytes())
    if settings.VECTOR_STORE_FILE.exists():
        stat = settings.VECTOR_STORE_FILE.stat()
        digest.update(f"{stat.st_size}-{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


VERSION = _fingerprint()  # taken once at start, to match the code that is actually loaded


def _load() -> dict:
    try:
        data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data["answers"] if data.get("version") == VERSION else {}


def _key(agent: str, question: str) -> str:
    """Ignore capitals, extra spaces and a final ? or . when matching questions."""
    return f"{agent}: {' '.join(question.lower().split()).rstrip(' ?.!')}"


def get(agent: str, question: str) -> dict | None:
    return _load().get(_key(agent, question))


def put(agent: str, question: str, result: dict) -> None:
    answers = _load()
    answers[_key(agent, question)] = result
    CACHE_FILE.parent.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps({"version": VERSION, "answers": answers}, ensure_ascii=False, indent=1),
                          encoding="utf-8")


def clear() -> None:
    CACHE_FILE.unlink(missing_ok=True)
