"""graph_agent.py - corrective RAG with two guardrails, built as a LangGraph workflow.

    question -> guardrail_scope --(some part about the papers)--> guardrail_query -> retrieve -> generate -> END
                       |
                (nothing about the papers)
                       +--> dont_know -> END

Guardrail 1 (guardrail_scope): splits the message; only the parts about the research papers are
                               answered, and the rest get "I don't know".
Guardrail 2 (guardrail_query): the search query is checked and improved before searching.
The evals run afterwards, outside the agent (evals.py).
"""
from collections.abc import Callable
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

import settings
from embed_chunks import get_vector_store
from guardrails import DONT_KNOW, add_refusals, check_scope, guardrail_report, improve_query

llm = ChatOllama(model=settings.CHAT_MODEL, temperature=0, reasoning=False,
                 num_ctx=settings.NUM_CTX, keep_alive=settings.KEEP_ALIVE)
_store = None


def store():
    global _store
    if _store is None:
        _store = get_vector_store()
    return _store


# ---------- 1. STATE: the "notebook" every step reads from and writes to ----------
class State(TypedDict, total=False):
    question: str        # the user's original question
    scope: dict          # guardrail 1's decision: in-scope and out-of-scope parts
    task: str            # the part of the question the agent should answer
    query: str           # the search query guardrail 2 approved
    query_note: str      # what guardrail 2 did (kept or improved)
    passages: list       # retrieved text, labelled [title | page N]
    answer: str


# ---------- 2. NODES: each step is one plain Python function ----------
def guardrail_scope(state: State) -> dict:
    scope = check_scope(state["question"])
    return {"scope": scope, "task": scope["answerable"]}


def guardrail_query(state: State) -> dict:
    query, note = improve_query(state["task"], state["task"])
    return {"query": query, "query_note": note}


def retrieve(state: State) -> dict:
    docs = store().similarity_search(state["query"], k=settings.TOP_K)
    return {"passages": [f"[{d.metadata['title']} | page {d.metadata['page']}]\n{d.page_content}" for d in docs]}


def generate(state: State) -> dict:
    passages = "\n\n---\n\n".join(state["passages"])
    prompt = f"""You are a careful research assistant. Answer the question using ONLY the passages below.

Rules:
1. Keep the same scope as the passage. If it says 'healthcare', don't say 'diabetes'.
2. If a passage describes OTHER studies (a literature review), say "the paper's literature review notes...".
3. Support each claim with a short quote copied word for word from the passage, in quotation marks, followed by its citation.
4. Cite as [Paper title | page N], copying the label above the passage exactly.
5. If the passages do not answer the question, reply only: "{DONT_KNOW}"
6. Do not give medical advice.
7. Write in plain language that someone with no medical or technical background can follow. Explain any technical term briefly.

Passages:
{passages}

Question: {state['task']}"""
    return {"answer": llm.invoke(prompt).content}


def dont_know(state: State) -> dict:
    return {"answer": DONT_KNOW, "passages": []}


# ---------- 3. ROUTER: guardrail 1 decides which way to go ----------
def after_scope(state: State) -> str:
    return "guardrail_query" if state["task"] else "dont_know"


# ---------- 4. GRAPH: connect the steps ----------
builder = StateGraph(State)
for name, fn in [("guardrail_scope", guardrail_scope), ("guardrail_query", guardrail_query),
                 ("retrieve", retrieve), ("generate", generate), ("dont_know", dont_know)]:
    builder.add_node(name, fn)

builder.add_edge(START, "guardrail_scope")
builder.add_conditional_edges("guardrail_scope", after_scope, ["guardrail_query", "dont_know"])
builder.add_edge("guardrail_query", "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)
builder.add_edge("dont_know", END)

graph = builder.compile()


def run(question: str, on_step: Callable[[str], None] | None = None) -> dict:
    """Answer, the passages used, the steps taken and the guardrail report.
    on_step(node_name) is called as each step finishes (the app uses it to show progress)."""
    steps, final = [], {}
    for update in graph.stream({"question": question}, stream_mode="updates"):
        for node, values in update.items():
            steps.append(node)
            final.update(values)
            if on_step:
                on_step(node)
    scope = final["scope"]
    answer = final.get("answer", "")
    if scope["answerable"]:
        answer = add_refusals(answer, scope["out_of_scope"])  # "I don't know" for the out-of-scope parts
    notes = [final["query_note"]] if final.get("query_note") else []
    return {"answer": answer, "passages": final.get("passages", []), "steps": steps,
            "task": scope["answerable"], "guardrails": guardrail_report(scope, notes, answer)}


def ask(question):
    """Returns (answer, steps)."""
    result = run(question)
    return result["answer"], result["steps"]


if __name__ == "__main__":
    print("Diabetes research agent (LangGraph corrective RAG). Type 'quit' to exit.")
    while (question := input("\nYou: ").strip()).lower() != "quit":
        result = run(question)
        print(f"\nAgent: {result['answer']}")
        for g in result["guardrails"]:
            print(f"  [{g['name']}: {g['status']}] {g['detail']}")
