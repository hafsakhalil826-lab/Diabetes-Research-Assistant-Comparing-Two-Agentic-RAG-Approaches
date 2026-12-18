"""guardrails.py - the two guardrails both agents use.

Guardrail 1 (check_scope):   splits the message into its separate questions. Questions about the
                             research papers are answered; the rest get "I don't know". If nothing
                             is about the papers, the agent is not run at all.
Guardrail 2 (improve_query): every search query is checked before searching, and replaced
                             with a better one if it is vague or badly worded.

guardrail_report() turns what happened into the lines shown at the end of each answer.
"""
import json
import re

from langchain_ollama import ChatOllama

import settings

DONT_KNOW = "I don't know. The research papers in this collection don't cover this question."

llm = ChatOllama(model=settings.CHAT_MODEL, temperature=0, reasoning=False,
                 num_ctx=settings.NUM_CTX, keep_alive=settings.KEEP_ALIVE)
llm_json = ChatOllama(model=settings.CHAT_MODEL, temperature=0, reasoning=False, format="json",
                      num_ctx=settings.NUM_CTX, keep_alive=settings.KEEP_ALIVE)
PAPERS = sorted(p.stem.replace("_", " ") for p in settings.RAW_DIR.iterdir()
                if p.suffix.lower() in {".pdf", ".txt", ".md"})


def is_dont_know(answer: str) -> bool:
    """True for an 'I don't know' answer (one that cites nothing)."""
    text = answer.lower().replace("’", "'")
    return "|" not in answer and any(p in text for p in ("don't know", "do not know", "don't cover", "do not cover"))


def check_scope(question: str) -> dict:
    """GUARDRAIL 1: split the message into questions and sort them into in scope / out of scope.

    Returns {"answerable": the in-scope part as one question ("" if none),
             "in_scope": [...], "out_of_scope": [...], "reason": short explanation}."""
    papers = "\n".join(f"- {title}" for title in PAPERS)
    prompt = f"""You are a guardrail for a research assistant. It may only answer questions about these research papers:
{papers}

User message: {question}

Split the user message into its separate questions, each rewritten as a complete question in the user's words.
A question is IN scope if it is a research question these papers could help answer.
It is OUT of scope if it is unrelated to the papers' topics, or if it asks for personal medical advice
(for example what dose to take, or whether someone should start or stop a medicine).

Reply with JSON only, in this form:
{{"in_scope": ["..."], "out_of_scope": ["..."], "reason": "one short sentence"}}"""
    try:
        data = json.loads(llm_json.invoke(prompt).content)
        in_scope = [q.strip() for q in data.get("in_scope", []) if isinstance(q, str) and q.strip()]
        out_scope = [q.strip() for q in data.get("out_of_scope", []) if isinstance(q, str) and q.strip()]
        reason = str(data.get("reason", "")).strip()
    except (json.JSONDecodeError, AttributeError):
        # The model didn't return usable JSON: treat the whole message as one question and let the
        # agent's own "I don't know" rule handle anything the papers don't cover.
        in_scope, out_scope, reason = [question], [], "Could not split the question, so it was passed on whole."
    if not in_scope and not out_scope:
        in_scope = [question]
    return {"answerable": " ".join(in_scope), "in_scope": in_scope, "out_of_scope": out_scope,
            "reason": reason or ("Related to the papers." if in_scope else "Not related to the papers.")}


def add_refusals(answer: str, out_of_scope: list[str]) -> str:
    """After answering the in-scope part, say 'I don't know' to each out-of-scope part."""
    notes = [f"*I don't know: \u201c{q}\u201d isn't covered by the research papers.*" for q in out_of_scope]
    return answer + ("\n\n---\n" + "\n\n".join(notes) if notes else "")


def improve_query(question: str, query: str) -> tuple[str, str]:
    """GUARDRAIL 2: keep a good search query, or replace it with a better one.
    Returns (query to search with, note explaining what happened)."""
    prompt = f"""You check search queries for a search engine over diabetes research papers.

If the search query is specific and uses words likely to appear in research papers, reply with exactly: KEEP
Otherwise reply with only a better search query of at most 12 words, and nothing else.

User question: {question}
Search query: {query}"""
    reply = llm.invoke(prompt).content.strip()
    better = reply.splitlines()[0].strip().strip('"\'') if reply else ""
    if not better or better.upper().startswith("KEEP") or better.lower() == query.lower():
        return query, f"Query kept: “{query}”"
    return better, f"Query improved: “{query}” → “{better}”"


def guardrail_report(scope: dict, query_notes: list[str], answer: str) -> list[dict]:
    """The two guardrail lines shown at the end of an answer."""
    quote = lambda items: "; ".join(f"\u201c{q}\u201d" for q in items)
    g1 = {"name": "Guardrail 1", "label": "Question is about the research papers"}
    if not scope["answerable"]:
        g1 |= {"status": "blocked", "detail": f"Out of scope ({scope['reason']}), so it answered \u201cI don't know\u201d."}
    elif scope["out_of_scope"]:
        g1 |= {"status": "partial", "detail": f"Answered: {quote(scope['in_scope'])}. "
                                              f"Not answered, out of scope: {quote(scope['out_of_scope'])}."}
    else:
        g1 |= {"status": "pass", "detail": scope["reason"]}

    g2 = {"name": "Guardrail 2", "label": "Search query checked"}
    if not scope["answerable"]:
        g2 |= {"status": "skipped", "detail": "Not needed: nothing is searched for an out-of-scope question."}
    elif query_notes:
        g2 |= {"status": "pass", "detail": " \u00b7 ".join(query_notes)}
    elif is_dont_know(answer):
        g2 |= {"status": "skipped", "detail": "The agent said it doesn't know without searching."}
    else:
        g2 |= {"status": "fail", "detail": "The agent answered without searching the papers."}
    return [g1, g2]
