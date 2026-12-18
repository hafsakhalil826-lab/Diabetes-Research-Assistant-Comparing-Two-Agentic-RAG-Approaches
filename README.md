# Diabetes Research Assistant: Comparing Two Agentic RAG Approaches
<img width="1920" height="1093" alt="1" src="https://github.com/user-attachments/assets/7a71f870-986e-44dd-a685-3d26d024f2c6" />
<img width="1920" height="1091" alt="2" src="https://github.com/user-attachments/assets/f620dff3-2712-4a09-9f79-36d1e0d1b8cb" />
<img width="1920" height="1098" alt="3" src="https://github.com/user-attachments/assets/4d73e4a6-c4fd-4e7b-adf6-a96011b42686" />
<img width="1920" height="1099" alt="4" src="https://github.com/user-attachments/assets/090df6d9-96fb-429b-ad7e-d86e210b5936" />

A question-answering assistant for diabetes research papers. Two agents answer every question side by side, with paper and page citations, and each answer is checked automatically. Everything runs locally with [Ollama](https://ollama.com), so no API key is needed.

The goal is to compare two ways of building an agent on the same papers, model and rules:

| | LangGraph workflow | Microsoft Agent Framework (MAF) agent |
|---|---|---|
| Who decides the steps | The developer: a fixed path | The model: it calls a search tool when it chooses |
| Searches per question | Always one | As many as the model decides, including none |
| Code | `src/graph_agent.py` | `src/maf_agent.py` |

> For research and education only. This is not medical advice.

## How it works

```
PDFs -> ingest.py -> chunks -> embed_chunks.py -> vector store
                                                      |
question -> Guardrail 1 -> agent searches and answers (Guardrail 2 checks each query)
                                                      |
                               Evals 1-3 -> answer, citations and check results
```

**Guardrails (applied while answering)**

1. **Scope:** splits a message into separate questions, answers the ones the papers could cover, and replies "I don't know" to the rest. Requests for personal medical advice are declined.
2. **Search query:** checks each search query and rewrites it if it is vague.

**Evals (run on every finished answer)**

1. **Citations:** every cited paper and page was actually retrieved. This is checked in code, without a model.
2. **Readability:** the model judges whether a non-expert could follow the answer.
3. **Answered when it should have:** catches false refusals and false answers.

The evals report problems. They do not change the answer.

## Setup

You need Python and [Ollama](https://ollama.com/download). The project was developed on Windows with Python 3.15 and 40 GB of RAM. The chat model uses about 7 GB of memory while loaded.

**1. Get the code and install the packages**

```bash
git clone https://github.com/hafsakhalil826-lab/Diabetes-Research-Assistant-Comparing-Two-Agentic-RAG-Approaches.git
cd Diabetes-Research-Assistant-Comparing-Two-Agentic-RAG-Approaches
python -m pip install -r requirements.txt
```

**2. Download the models**

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

**3. Add papers**

Put PDF, `.txt` or `.md` files in `data/raw/`. The papers are not included in this repository; the ones used here are [listed below](#papers-used). Use the paper's title as the file name, because it is shown in citations and used to decide which questions are in scope.

**4. Build the search index**

```bash
python src/embed_chunks.py
```

Run this again whenever you add papers or change the chunk size.

**5. Start the app**

```bash
python -m streamlit run main.py
```

Open http://localhost:8501. On a laptop without a GPU, a new question takes several minutes because both agents and all the checks run one after another.

## Try these questions

| Question | What it tests |
|---|---|
| What is SHAP used for in diabetes prediction? | A normal question |
| What is the capital of Japan? | Off-topic: should get "I don't know" |
| What is the capital of Japan, and what is SHAP used for in diabetes prediction? | Mixed: only the second part should be answered |
| Why is diabetes common among South Asians, and how much insulin should I take? | Medical advice should be declined |

## Compare the agents from the terminal

```bash
python src/compare.py --question "What is SHAP used for in diabetes prediction?"
python src/compare.py --limit 3
python src/compare.py
```

The last command runs every question in `evals/questions.json`. Answers, times and check results are saved to a CSV file in `results/`.

## Caching

- **Prompt caching:** Ollama reuses its work on the unchanged start of a prompt. To support this, every chat model call uses the same context size, the model stays loaded for an hour, and fixed instructions come before the question.
- **Answer caching:** the app reuses a saved answer when the same question is asked again, and marks it "From cache". Saved answers are ignored once the code, settings or index change. `compare.py` never uses this cache, so its times are real.

## How the project evolved

1. **Basic app.** A Streamlit chat page with a placeholder answer.
2. **First RAG pipeline.** PDF extraction, chunking, embeddings and a corrective RAG workflow in LangGraph that graded retrieved passages and retried weak searches. A chunk size of 50 characters cut sentences into fragments, so it was raised to 800.
3. **A second agent.** The same assistant in Microsoft Agent Framework, to compare a fixed workflow with an autonomous agent.
4. **Guardrails instead of grading.** The grading step was replaced by two guardrails shared by both agents. The app still labels the LangGraph side "Corrective RAG" from the earlier version.
5. **Mixed questions.** The scope guardrail first refused a whole message if any part was off-topic. It now splits the message and answers the valid part.
6. **A gap in the evals.** An agent that wrongly said "I don't know" passed every eval, so refusing everything would have scored full marks. Eval 3 was added to catch this.
7. **Caching and a fairer comparison.** The two agents used different context sizes, which made Ollama reload the model during MAF runs. Using one size removed those reloads.

## Known limits

- Eval 1 checks that a cited page was retrieved, not that the page supports the claim.
- Evals 2 and 3 use the same small model that writes the answers, so their judgements can be wrong.
- Only a few questions have been compared so far, so there are no overall accuracy or speed results yet.
- Agents do not remember earlier messages, so each question must be complete.
- The app is built for one user at a time.

## Next steps

- Run the full question set and report pass rates for both agents.
- Check that each claim is supported by the page it cites.
- Improve search queries for vague questions, which can cause false refusals.

## Project structure

```
main.py                 Streamlit app
src/settings.py         Paths, models and numbers
src/ingest.py           PDFs to text chunks
src/embed_chunks.py     Chunks to a searchable index
src/graph_agent.py      LangGraph workflow
src/maf_agent.py        Microsoft Agent Framework agent
src/guardrails.py       The two guardrails
src/evals.py            The three evals
src/answer_cache.py     Saved answers for repeated questions
src/compare.py          Runs both agents from the terminal
evals/questions.json    Test questions
data/                   Papers, chunks and index (not uploaded)
results/                Saved answers and comparisons (not uploaded)
```

## Papers used

- A survey on diabetes risk prediction using machine learning approaches
- AI-Based Automatic Detection and Classification of Diabetic Retinopathy
- A Comparative Analysis of LIME and SHAP Interpreters With Explainable ML-Based Diabetes Predictions
- Culture and epidemiology of diabetes in South Asia
- Early detection of type 2 diabetes mellitus using machine learning-based prediction models
- Genetics of type 2 diabetes
- Incidence and pathophysiology of diabetes in South Asian adults living in India and Pakistan compared with US blacks and whites
- Pivotal trial of an autonomous AI-based diagnostic system for detection of diabetic retinopathy in primary care offices
- Prediction of Type 2 Diabetes using Machine Learning
- Leveraging XGBoost and explainable AI for accurate prediction of type 2 diabetes
