# Azentio — Local RBAC-Aware Financial-Data Assistant

A fully **local / offline** agentic RAG system over company filings (Apple 10-K
PDFs + 10-Q Excel). Ask questions in natural language; agents fetch the right
data, **enforce role-based access at the data layer**, and **learn from
feedback**. No API keys, no cloud.

## What it does (maps to the assignment)

| Requirement | Implementation |
|---|---|
| **Ingestion** (PDF + Excel) | `ingest/` — `pymupdf`+`pdfplumber` for 10-Ks, `pandas` for Excel; tables kept intact |
| **Understanding layer** | Section-aware chunks + local embeddings in Chroma, a structured **metrics table** (SQLite) for exact numbers, and per-file **understanding JSON** (summary, class breakdown) |
| **RBAC** | Every chunk tagged with a `data_class`; access = **metadata filter on the vector query** (`store/vectordb.py`). Restricted chunks are *never retrieved*, so nothing leaks even when combining sources |
| **Feedback loop** | `store/feedback_db.py` — 👍/👎 + corrections. Corrections become few-shot examples for similar future queries; down-votes penalise chunks in re-ranking |
| **Query interface** | Streamlit UI (`app.py`) + CLI (`cli.py`) |
| **Prompt-injection defence** (bonus) | Injection scrubbing at ingestion (`classifier.py`), input guardrail on user questions, and an output leak-check (`guardrails.py`) |

## Roles

| Role | Access |
|---|---|
| **CEO** | everything |
| **CTO** | most — but **not** headcount / compensation |
| **HR** | people data + public financials |
| **Analyst** | public financials only |

## Setup

```bash
# 1. Python deps
pip install -r requirements.txt

# 2. Local LLM (once) — install Ollama from https://ollama.com
ollama pull llama3.1:8b

# 3. Get data: download Apple's 10-K PDFs + 10-Q Excel from
#    https://investor.apple.com/  and drop them into ./data/

# 4. Build the index (ingestion + understanding layer)
python -m ingest.build_index

# 5. Run it
streamlit run app.py
#   ...or headless:
python cli.py --role CTO "How did revenue change over the last 3 years?"
```

> The system runs even if Ollama isn't up — it degrades to returning the
> retrieved evidence, so RBAC and retrieval are demoable without the LLM.

## Why these choices (accuracy & efficiency)

- **Precompute** chunks, embeddings, understanding files, and the metrics table
  — expensive, reusable, question-independent work done once at ingestion.
  **Compute live** only the retrieval + reasoning that depends on the question.
- **Hybrid retrieval** (vector + BM25): embeddings for meaning, BM25 for exact
  financial terms — cuts both misses and hallucination.
- **Structured metrics table** answers hard numbers deterministically instead of
  hoping the LLM reads a table correctly.
- **Low temperature + strict "answer only from context" system prompt + inline
  citations** keep answers grounded and verifiable.
- **RBAC at the data layer** (not the prompt): the model physically never sees
  restricted chunks, which is far stronger than asking it politely not to tell.

## Layout

```
azentio/
├── config.py            # paths, models, ROLES + data-class permissions
├── ingest/              # pdf/excel loaders, chunker, classifier, build_index
├── store/               # embeddings, chroma (RBAC filter), metrics + feedback DBs
├── agent/               # llm (ollama), retriever (hybrid+feedback), guardrails, agent
├── app.py               # Streamlit UI
├── cli.py               # headless CLI
└── data/                # <- your Apple filings
```
