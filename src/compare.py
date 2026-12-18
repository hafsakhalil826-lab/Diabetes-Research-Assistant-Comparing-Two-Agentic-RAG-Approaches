"""compare.py - ask the corrective RAG agent and the MAF agent the same questions.

For each question, corrective RAG (LangGraph) answers first, then the MAF agent.
Both answers are printed and saved side by side, with the result of each check:
  Guardrail 1 (question about the papers), Guardrail 2 (search query checked),
  Eval 1 (correct paper citations), Eval 2 (easy to understand),
  Eval 3 (answered when it should have: uses "should_refuse" from questions.json when present).

Usage:
  python src/compare.py                  all questions in evals/questions.json
  python src/compare.py --limit 3        first 3 questions only, for a quick try
  python src/compare.py --question "What is SHAP used for in diabetes prediction?"
                                         one question of your own

Results: results/compare_<date-time>.csv, one row per question, saved after every question.
"""
import argparse
import csv
import json
import time
from datetime import datetime

import graph_agent
from evals import run_evals
import maf_agent
import settings

QUESTIONS_FILE = settings.ROOT / "evals" / "questions.json"
RESULTS_DIR = settings.ROOT / "results"
AGENTS = [("crag", "Corrective RAG (LangGraph)", graph_agent.run),
          ("maf", "Microsoft Agent Framework", maf_agent.run)]


def ask_agent(run, question: str, expected_answerable: bool | None = None) -> dict:
    start = time.perf_counter()
    try:
        result, error = run(question), ""
    except Exception as exc:  # keep going: one failure shouldn't lose the whole run
        result, error = {"answer": "", "steps": [], "passages": [], "guardrails": []}, f"{type(exc).__name__}: {exc}"
    seconds = round(time.perf_counter() - start, 1)
    checks = [] if error else result["guardrails"] + run_evals(
        question, result["answer"], result["passages"], task=result["task"], expected_answerable=expected_answerable)
    return {
        "answer": result["answer"],
        "seconds": seconds,
        "searches": sum(s == "retrieve" or s.startswith("search_papers") for s in result["steps"]),
        "steps": " -> ".join(result["steps"]),
        "pages_retrieved": "; ".join(dict.fromkeys(p.split("\n", 1)[0] for p in result["passages"])),
        "error": error,
        **{f"{c['name'].lower().replace(' ', '')}": c["status"] for c in checks},           # e.g. guardrail1: pass
        **{f"{c['name'].lower().replace(' ', '')}_detail": c["detail"] for c in checks},
    }


def main():
    parser = argparse.ArgumentParser(description="Ask both agents the same questions.")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--question", help="ask just this one question instead of the question file")
    args = parser.parse_args()

    if args.question:
        questions = [{"id": "custom", "type": "custom", "question": args.question}]
    else:
        questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))[: args.limit]
    RESULTS_DIR.mkdir(exist_ok=True)
    out_file = RESULTS_DIR / f"compare_{datetime.now():%Y%m%d_%H%M}.csv"
    print(f"Model: {settings.CHAT_MODEL} | {len(questions)} questions -> {out_file}")

    rows = []
    for item in questions:
        print(f"\n{'=' * 90}\n[{item['id']}] {item['question']}")
        row = {"id": item["id"], "type": item["type"], "question": item["question"]}
        for key, name, run in AGENTS:  # corrective RAG first, then MAF
            expected = None if "should_refuse" not in item else not item["should_refuse"]
            result = ask_agent(run, item["question"], expected)
            print(f"\n--- {name}  ({result['seconds']}s)\n{result['error'] or result['answer']}")
            for check in ("guardrail1", "guardrail2", "eval1", "eval2", "eval3"):
                if check in result:
                    print(f"  {check}: {result[check]:<8} {result[check + '_detail']}")
            row.update({f"{key}_{field}": value for field, value in result.items()})
        rows.append(row)
        fields = list(dict.fromkeys(k for r in rows for k in r))  # all columns seen so far

        with open(out_file, "w", newline="", encoding="utf-8-sig") as f:  # saved after every question
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    for key, name, _ in AGENTS:
        times = [r[f"{key}_seconds"] for r in rows]
        searches = [r[f"{key}_searches"] for r in rows]
        print(f"\n{name}: average {sum(times) / len(times):.1f}s, {sum(searches) / len(searches):.1f} searches per question")
        for check in ("guardrail1", "guardrail2", "eval1", "eval2", "eval3"):
            statuses = [r.get(f"{key}_{check}", "") for r in rows]
            print(f"  {check}: " + ", ".join(f"{s} {statuses.count(s)}" for s in sorted(set(statuses)) if s))
    print(f"\nAll answers saved to {out_file}")


if __name__ == "__main__":
    main()
