"""maf_agent.py - the same research assistant, built with Microsoft Agent Framework (MAF).

How it differs from graph_agent.py (LangGraph corrective RAG):
  - graph_agent.py: YOU fix the workflow (guardrail 1 -> guardrail 2 -> retrieve -> generate).
  - maf_agent.py: the MODEL drives. It gets one tool, search_papers, and decides itself
    when to search, how often, and with what words.

The same two guardrails apply (guardrails.py):
  Guardrail 1 runs before the agent: it splits the message, the agent answers only the parts about
  the papers, and the rest get "I don't know" (if nothing is about the papers, the agent isn't run).
  Guardrail 2 runs inside the search_papers tool: every query the agent writes is checked and
  improved before it is searched.

Kept the same as graph_agent.py, so the comparison is fair:
  same papers and vector store, same model (settings.CHAT_MODEL), temperature 0,
  TOP_K passages per search, the same [Paper title | page N] labels, the same answer rules.

Run on its own:  python src/maf_agent.py
"""
import asyncio
from typing import Annotated

from agent_framework import tool
from agent_framework.ollama import OllamaChatClient

import settings
from embed_chunks import get_vector_store
from guardrails import DONT_KNOW, add_refusals, check_scope, guardrail_report, improve_query

INSTRUCTIONS = f"""You are a careful research assistant for a collection of diabetes research papers.

Before answering, ALWAYS call the search_papers tool. You may search again with different
words if the first results don't answer the question.

Rules for the answer:
1. Use ONLY the passages returned by search_papers.
2. Keep the same scope as the passage. If it says 'healthcare', don't say 'diabetes'.
3. If a passage describes OTHER studies (a literature review), say "the paper's literature review notes...".
4. Support each claim with a short quote copied word for word from the passage, in quotation marks, followed by its citation.
5. Cite as [Paper title | page N], copying the label above the passage exactly.
6. If the passages do not answer the question, reply only: "{DONT_KNOW}"
7. Do not give medical advice.
8. Write in plain language that someone with no medical or technical background can follow. Explain any technical term briefly."""

_store = None
_run_log: dict = {"question": "", "steps": [], "passages": [], "query_notes": []}  # filled during one run


def store():
    global _store
    if _store is None:
        _store = get_vector_store()
    return _store


# ---------- 1. TOOL: the only thing the agent can do ----------
@tool(approval_mode="never_require")
def search_papers(
    query: Annotated[str, "What to look for in the diabetes research papers, in a few words."],
) -> str:
    """Search the diabetes research papers. Returns passages labelled [Paper title | page N]."""
    query, note = improve_query(_run_log["question"], query)  # GUARDRAIL 2
    _run_log["query_notes"].append(note)
    docs = store().similarity_search(query, k=settings.TOP_K)
    passages = [f"[{d.metadata['title']} | page {d.metadata['page']}]\n{d.page_content}" for d in docs]
    _run_log["steps"].append(f"search_papers('{query}')")
    _run_log["passages"].extend(passages)
    return "\n\n---\n\n".join(passages)


# ---------- 2. AGENT: model + instructions + tool ----------
def make_agent():
    # Built fresh for every question: asyncio.run() closes its event loop when it finishes,
    # and a client created in an earlier loop can't be reused in the next one.
    client = OllamaChatClient(model=settings.CHAT_MODEL)
    return client.as_agent(
        name="DiabetesResearchAgent",
        instructions=INSTRUCTIONS,
        tools=[search_papers],
        # same num_ctx as every other model call, so Ollama keeps the model (and its cache) loaded
        default_options={"temperature": 0, "think": False, "num_ctx": settings.NUM_CTX,
                         "keep_alive": settings.KEEP_ALIVE},
    )


# ---------- 3. RUN: same shape as graph_agent.run() ----------
async def _ask(question: str) -> str:
    response = await make_agent().run(question)
    return response.text


def run(question: str) -> dict:
    """Answer, the passages the agent saw, the steps taken and the guardrail report."""
    scope = check_scope(question)  # GUARDRAIL 1
    task = scope["answerable"]     # only the part of the question about the papers
    _run_log.update(question=task, steps=[], passages=[], query_notes=[])

    if task:
        answer = add_refusals(asyncio.run(_ask(task)), scope["out_of_scope"])
    else:
        answer = DONT_KNOW

    return {"answer": answer,
            "passages": list(dict.fromkeys(_run_log["passages"])),  # unique, in order
            "steps": (["guardrail_scope"] + _run_log["steps"] + ["answer"]) if task
                     else ["guardrail_scope", "dont_know"],
            "task": task, "guardrails": guardrail_report(scope, _run_log["query_notes"], answer)}


def ask(question: str):
    """Returns (answer, steps), exactly like graph_agent.ask()."""
    result = run(question)
    return result["answer"], result["steps"]


if __name__ == "__main__":
    print(f"Diabetes research agent (Microsoft Agent Framework, {settings.CHAT_MODEL}). Type 'quit' to exit.")
    while (question := input("\nYou: ").strip()).lower() != "quit":
        result = run(question)
        print(f"\nAgent: {result['answer']}")
        for g in result["guardrails"]:
            print(f"  [{g['name']}: {g['status']}] {g['detail']}")
