import html
import json
import re
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
import answer_cache
import settings
from evals import run_evals

RAW_DIR = settings.RAW_DIR
RAW_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = settings.ROOT / "results" / "chat_history.json"  # conversation survives restarts


def load_history() -> list:
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save_history(messages: list) -> None:
    HISTORY_FILE.parent.mkdir(exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")

AGENTS = {
    "crag": ("Corrective RAG", "LangGraph · fixed workflow with both guardrails built in"),
    "maf": ("Microsoft Agent Framework", "Autonomous agent · the model decides when to search"),
}
STEP_LABELS = {  # shown only while the agent is working
    "guardrail_scope": "Guardrail 1: checking the question is about the papers",
    "guardrail_query": "Guardrail 2: checking the search query",
    "retrieve": "Searching the papers",
    "generate": "Writing the answer",
    "dont_know": "Out of scope: answering \u201cI don't know\u201d",
}
STATUS = {  # status -> (icon, word, css class)
    "pass": ("\u2713", "Passed", "pass"),
    "fail": ("\u2717", "Failed", "fail"),
    "blocked": ("\u26d4", "Blocked", "blocked"),
    "partial": ("\u25d0", "Partly blocked", "blocked"),
    "skipped": ("\u2013", "Not needed", "skipped"),
}
EXAMPLES = [
    "Which machine learning models were used to predict type 2 diabetes?",
    "What is SHAP used for in diabetes prediction?",
    "Why is diabetes common among South Asians?",
    "How accurate was the AI system for detecting diabetic retinopathy?",
]

st.set_page_config(page_title="Diabetes Research Assistant", page_icon="🩺", layout="wide")
st.markdown(
    """<style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@500;600&family=Inter:wght@400;500;600&display=swap');
    html, body, [class*="css"], .stMarkdown, .stChatMessage {font-family: 'Inter', sans-serif;}
    h1, h2, h3, h4 {font-family: 'Source Serif 4', Georgia, serif !important; color: #12345B; letter-spacing: -0.01em;}
    .block-container {padding-top: 4.5rem; max-width: 1280px;}  /* clears Streamlit's top bar */

    .masthead {border-bottom: 3px solid #1D4E89; padding-bottom: 0.9rem; margin-bottom: 1.4rem;}
    .masthead h1 {margin: 0.15rem 0 0.25rem 0; font-size: 2.1rem; padding: 0;}
    .masthead p {margin: 0; color: #4A5B70; font-size: 0.95rem;}

    .agent-head {border-left: 4px solid #1D4E89; padding: 0.15rem 0 0.15rem 0.7rem; margin-bottom: 0.6rem;}
    .agent-head.maf {border-left-color: #6C8EBF;}
    .agent-head .name {font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; font-size: 1.1rem; color: #12345B;}
    .agent-head .desc {font-size: 0.78rem; color: #5B6B7F;}
    .meta {font-size: 0.8rem; color: #6B7A8C; margin: 0.5rem 0 0.4rem 0;}

    .checks {border: 1px solid #DCE5F0; border-radius: 8px; background: #F7FAFD; padding: 0.6rem 0.8rem; margin-top: 0.4rem;}
    .checks-title {font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
                   color: #3A6EA5; margin-bottom: 0.35rem;}
    .check {padding: 0.3rem 0; border-top: 1px solid #E6EDF5;}
    .check:first-of-type {border-top: none;}
    .check-line {display: flex; justify-content: space-between; gap: 0.6rem; font-size: 0.86rem; color: #1B2A41;}
    .check-name {font-weight: 600;}
    .check-status {font-weight: 600; white-space: nowrap;}
    .check-status.pass {color: #1D4E89;}
    .check-status.fail {color: #B45309;}
    .check-status.blocked {color: #9F1239;}
    .check-status.skipped {color: #6B7A8C;}
    .check-detail {font-size: 0.76rem; color: #5B6B7F; margin-top: 0.1rem;}
    .check.clash {background: #FFF7ED; margin: 0 -0.8rem; padding: 0.3rem 0.8rem;}

    [data-testid="stSidebar"] {border-right: 1px solid #DCE5F0;}
    [data-testid="stSidebar"] h1 {font-size: 1.25rem;}
    [data-testid="stMetricValue"] {color: #1D4E89; font-family: 'Source Serif 4', serif;}
    .stButton button {border: 1px solid #C9D7E8; background: #FFFFFF; color: #1B2A41; text-align: left;}
    .stButton button:hover {border-color: #1D4E89; color: #1D4E89; background: #F2F6FB;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def paper_titles() -> list[str]:
    return sorted(p.stem.replace("_", " ") for p in RAW_DIR.iterdir()
                  if p.suffix.lower() in {".pdf", ".txt", ".md"})


@st.cache_data
def chunk_count() -> int:
    if not settings.CHUNKS_FILE.exists():
        return 0
    with open(settings.CHUNKS_FILE, encoding="utf-8") as f:
        return sum(1 for _ in f)


def sources_in(answer: str) -> list[str]:
    """Unique '[Title | page N]' citations, in the order they appear."""
    found = re.findall(r"\[([^\[\]|]+?)\s*\|\s*page\s*(\d+)\s*\]", answer)
    return list(dict.fromkeys(f"{title.strip().replace('_', ' ')}, p. {page}" for title, page in found))


def agent_header(key: str) -> None:
    name, desc = AGENTS[key]
    st.markdown(f"<div class='agent-head {key}'><div class='name'>{name}</div>"
                f"<div class='desc'>{desc}</div></div>", unsafe_allow_html=True)


def show_checks(checks: list[dict]) -> None:
    """The panel at the very end of an answer: guardrails 1-2 and evals 1-2, with any clash highlighted."""
    rows = []
    for c in checks:
        icon, word, css = STATUS[c["status"]]
        clash = " clash" if c["status"] in ("fail", "blocked", "partial") else ""
        rows.append(
            f"<div class='check{clash}'><div class='check-line'>"
            f"<span><span class='check-name'>{c['name']}</span> \u00b7 {html.escape(c['label'])}</span>"
            f"<span class='check-status {css}'>{icon} {word}</span></div>"
            f"<div class='check-detail'>{html.escape(c['detail'])}</div></div>")
    clashes = sum(c["status"] in ("fail", "blocked", "partial") for c in checks)
    title = "Guardrails & evals checked" + (f" \u00b7 {clashes} flagged" if clashes else " \u00b7 all clear")
    st.markdown(f"<div class='checks'><div class='checks-title'>{title}</div>{''.join(rows)}</div>",
                unsafe_allow_html=True)


def show_result(result: dict) -> None:
    """Render one agent's finished answer (used live and when replaying history)."""
    if result.get("error"):
        st.error(result["error"])
        return
    st.markdown(result["answer"])
    sources = sources_in(result["answer"])
    if sources:
        with st.expander(f"References ({len(sources)})"):
            for i, source in enumerate(sources, 1):
                st.markdown(f"{i}. {source}")
    if result.get("cached"):
        timing = f"\u26a1 From cache \u00b7 first answered in {result['seconds']:.0f} s"
    else:
        timing = f"Answered in {result['seconds']:.0f} s"
    st.markdown(f"<div class='meta'>{timing}</div>", unsafe_allow_html=True)
    show_checks(result["checks"])


def with_evals(question: str, result: dict, seconds: float, progress) -> dict:
    progress.info("Running eval 1 (citations), eval 2 (easy to understand) and eval 3 (answered when it should)...")
    checks = result["guardrails"] + run_evals(question, result["answer"], result["passages"], task=result.get("task"))
    progress.empty()
    return {"answer": result["answer"], "seconds": seconds, "checks": checks}


def run_crag(question: str) -> dict:
    import graph_agent
    progress = st.empty()
    progress.info("Corrective RAG is starting...")
    start = time.perf_counter()
    result = graph_agent.run(question, on_step=lambda node: progress.info(f"{STEP_LABELS.get(node, node)} \u2713"))
    return with_evals(question, result, time.perf_counter() - start, progress)


def run_maf(question: str) -> dict:
    import maf_agent  # loaded on first use
    progress = st.empty()
    progress.info("Guardrails checked, then the MAF agent researches and answers...")
    start = time.perf_counter()
    result = maf_agent.run(question)
    return with_evals(question, result, time.perf_counter() - start, progress)


def safely(agent: str, fn, question: str) -> dict:
    """Reuse a saved answer if there is one; otherwise run the agent and save its answer.
    One agent failing (e.g. Ollama not running) shouldn't hide the other agent's answer."""
    try:
        saved = answer_cache.get(agent, question)
        if saved:
            return saved | {"cached": True}
        result = fn(question)
        answer_cache.put(agent, question, result)
        return result
    except Exception as exc:
        return {"error": f"This agent failed: {type(exc).__name__}: {exc}"}


# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("Research Assistant")
    st.caption("Every question is answered by both agents: corrective RAG first, then the "
               "Microsoft Agent Framework agent, shown side by side.")
    st.markdown("**Checked on every answer**  \n"
                "Guardrail 1 \u00b7 question is about the papers  \n"
                "Guardrail 2 \u00b7 search query checked  \n"
                "Eval 1 \u00b7 correct paper citations  \n"
                "Eval 2 \u00b7 easy to understand  \n"
                "Eval 3 \u00b7 answered when it should have")

    st.divider()
    col1, col2 = st.columns(2)
    col1.metric("Papers", len(paper_titles()))
    col2.metric("Passages", chunk_count())
    st.caption(f"Model `{settings.CHAT_MODEL}` · Embeddings `{settings.EMBED_MODEL}` · Runs locally")

    with st.expander("Corpus"):
        for title in paper_titles():
            st.markdown(f"- {title}")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        save_history([])
        st.rerun()

    if st.button("Clear cached answers", use_container_width=True,
                 help="Repeated questions reuse their saved answer. Clear to make the agents answer again."):
        answer_cache.clear()
        st.toast("Cached answers cleared.")

    st.divider()
    st.caption("For research and educational use only. Not a substitute for professional medical advice.")

# ---------------- Main area ----------------
st.markdown(
    """<div class="masthead">
    <h1>Diabetes Research Assistant</h1>
    <p>Two agents answer each question from the same peer-reviewed papers, with page-level citations.</p>
    </div>""",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = load_history()  # earlier conversation, even after a restart

typed = st.chat_input("Ask a question about the research papers...")
question = typed or st.session_state.pop("pending", None)

if not st.session_state.messages and not question:  # hide suggestions once a question is asked
    st.markdown("#### Suggested questions")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, key=f"example_{i}", use_container_width=True):
            st.session_state.pending = example
            st.rerun()

for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🩺"):
            left, right = st.columns(2, gap="large")
            for col, key in [(left, "crag"), (right, "maf")]:
                with col:
                    agent_header(key)
                    show_result(msg[key])

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🩺"):
        if not settings.VECTOR_STORE_FILE.exists():
            st.markdown("The embeddings haven't been built yet. Run `python src/embed_chunks.py` first.")
        else:
            left, right = st.columns(2, gap="large")
            with left:
                agent_header("crag")
                crag = safely("crag", run_crag, question)          # 1st: corrective RAG
                show_result(crag)
            with right:
                agent_header("maf")
                maf = safely("maf", run_maf, question)            # 2nd: Microsoft Agent Framework
                show_result(maf)
            st.session_state.messages.append({"role": "assistant", "crag": crag, "maf": maf})
    save_history(st.session_state.messages)
