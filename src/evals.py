"""evals.py - three checks run on every finished answer, for both agents.

Eval 1 (eval1_citations):   every cited paper and page is one the agent actually retrieved. No model call.
Eval 2 (eval2_readability): the model judges whether a person with no medical or technical
                            background could understand the answer.
Eval 3 (eval3_answered):    did the agent answer when it should have? Catches false refusals
                            ("I don't know" when the papers DO cover it) and false answers
                            (answering when the papers don't). Without it, an agent could say
                            "I don't know" to everything and still pass evals 1 and 2.

The evals only report; they don't change the answer.
"""
import re

from langchain_ollama import ChatOllama

import settings
from embed_chunks import get_vector_store
from guardrails import is_dont_know

llm = ChatOllama(model=settings.CHAT_MODEL, temperature=0, reasoning=False,
                 num_ctx=settings.NUM_CTX, keep_alive=settings.KEEP_ALIVE)
_store = None


def store():
    global _store
    if _store is None:
        _store = get_vector_store()
    return _store


def eval1_citations(answer: str, passages: list[str]) -> dict:
    """EVAL 1: are the cited papers and pages correct?"""
    result = {"name": "Eval 1", "label": "Correct paper citations"}
    if is_dont_know(answer):
        return result | {"status": "pass", "detail": "No citations needed: the answer says it doesn't know."}

    retrieved = set()
    for passage in passages:
        title, page = passage.split("\n", 1)[0].strip("[]").rsplit(" | page ", 1)
        retrieved.add((title.strip().lower(), page.strip()))

    citations = re.findall(r"\[([^\[\]]*\|[^\[\]]*)\]", answer)
    if not citations:
        return result | {"status": "fail", "detail": "The answer doesn't cite any paper."}

    wrong = []
    for citation in citations:
        match = re.fullmatch(r"\s*(.+?)\s*\|\s*page\s*(\d+)\s*", citation)
        if not (match and (match[1].lower(), match[2]) in retrieved):
            wrong.append(citation)
    if wrong:
        examples = "; ".join(f"[{c.strip()}]" for c in wrong[:2])
        return result | {"status": "fail",
                         "detail": f"{len(wrong)} of {len(citations)} citations don't match a paper and page "
                                   f"that was retrieved: {examples}"}
    return result | {"status": "pass",
                     "detail": f"All {len(citations)} citations match papers and pages that were retrieved."}


def eval2_readability(question: str, answer: str) -> dict:
    """EVAL 2: is the answer easy to understand for a normal person?"""
    result = {"name": "Eval 2", "label": "Easy to understand"}
    if is_dont_know(answer):
        return result | {"status": "pass", "detail": "A short, clear “I don't know”."}
    prompt = f"""Judge whether a person with no medical or technical background could easily understand this answer.

Ignore the citations in [square brackets]. FAIL the answer if it uses jargon or abbreviations without explaining them,
has very long or tangled sentences, or is hard to follow. Otherwise PASS.
Reply with PASS or FAIL, then a dash, then one short reason.

Question: {question}

Answer:
{answer}"""
    reply = llm.invoke(prompt).content.strip()
    passed = reply.upper().startswith("PASS")
    reason = re.sub(r"^(PASS|FAIL)\W*", "", reply, flags=re.IGNORECASE).strip()
    return result | {"status": "pass" if passed else "fail", "detail": reason or ("Clear." if passed else "Hard to follow.")}


def judge_answerable(task: str, agent_passages: list[str]) -> tuple[bool, str]:
    """Can the papers answer this? Checked with an independent search (not the agent's own),
    plus whatever the agent retrieved, so an agent that skipped searching can't hide a false refusal."""
    docs = store().similarity_search(task, k=settings.TOP_K)
    own = [f"[{d.metadata['title']} | page {d.metadata['page']}]\n{d.page_content}" for d in docs]
    passages = list(dict.fromkeys(own + agent_passages))
    prompt = f"""Do the passages below contain information that answers the question, at least partly?
Reply with YES or NO, then a dash, then one short reason.

Passages from research papers:
{chr(10).join(passages)}

Question: {task}"""
    reply = llm.invoke(prompt).content.strip()
    reason = re.sub(r"^(YES|NO)\W*", "", reply, flags=re.IGNORECASE).strip()
    return reply.upper().startswith("YES"), f"judged from {len(passages)} passages: {reason}"


def eval3_answered(task: str, answer: str, passages: list[str], expected_answerable: bool | None = None) -> dict:
    """EVAL 3: did the agent answer when it should have, and refuse when it should have?

    task:                the in-scope part of the question ("" if Guardrail 1 found nothing in scope)
    expected_answerable: the label from evals/questions.json when there is one; otherwise judged."""
    result = {"name": "Eval 3", "label": "Answered when it should have"}
    refused = is_dont_know(answer)
    if not task:
        expected, how = False, "Guardrail 1 found nothing the papers cover"
    elif expected_answerable is not None:
        expected, how = expected_answerable, "label in evals/questions.json"
    else:
        expected, how = judge_answerable(task, passages)

    if expected and refused:
        return result | {"status": "fail", "detail": f"False refusal: the papers can answer this ({how}), "
                                                     f"but the agent said it doesn't know."}
    if not expected and not refused:
        return result | {"status": "fail", "detail": f"False answer: the papers don't cover this ({how}), "
                                                     f"but the agent answered anyway."}
    if refused:
        return result | {"status": "pass", "detail": f"Correctly said it doesn't know ({how})."}
    return result | {"status": "pass", "detail": f"Answered, and the papers do cover this ({how})."}


def run_evals(question: str, answer: str, passages: list[str], task: str | None = None,
              expected_answerable: bool | None = None) -> list[dict]:
    task = question if task is None else task
    return [eval1_citations(answer, passages), eval2_readability(question, answer),
            eval3_answered(task, answer, passages, expected_answerable)]
