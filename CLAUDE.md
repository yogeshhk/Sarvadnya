# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

**Sarvadnya (सर्वज्ञ)** is a collection of independent PoC (Proof-of-Concept) chatbot projects demonstrating RAG (Retrieval-Augmented Generation) and fine-tuning approaches for domain adaptation of LLMs. Bots sit in one folder per approach, `src/<category>/<project>/`; each is self-contained with its own `requirements.txt`, and each category has a `README.md`. **Kept** bots are maintained; **archived** ones stay as they are (list in `TODO.md`).

## Never delete the yoga sutra graph (author, 2026-12-25)

`src/graph_rag/ask_yogasutra/data/graph.json` is essential: it is the graph behind the GraphRAG project. Never delete,
overwrite or trim it, or `graph_orig.json`, in any clean-up. Both are tracked in git (author's decision, 2026-12-25,
accepting the copyright risk of the modern translations). Before this local folder is removed or re-cloned, confirm
that both are on GitHub.

## Project Structure

```
src/
├── naive_rag/  # Naive RAG
│   ├── ask_almanack/
│   ├── ask_faqs/
│   ├── ask_gandharva/
│   ├── ask_gst/  (kept)
│   ├── ask_kautilya/
│   ├── ask_medicine/
│   ├── ask_essays/
│   ├── ask_suntzu/
│   ├── ask_wikipedia/  (kept)
├── advanced_rag/  # Advanced RAG
│   ├── ask_bharat/  (kept)
│   ├── ask_floorplans/  (kept)
├── graph_rag/  # Graph RAG
│   ├── ask_biomedical/
│   ├── ask_graph/
│   ├── ask_yogasutra/  (kept)
├── agentic_rag/  # Agentic RAG
│   ├── ask_finance/  (kept)
├── structured_data/  # Structured data
│   ├── ask_dataframe/
│   ├── ask_text2star/
├── finetuning/  # Fine-tuning (SFT)
│   ├── ask_manahprarupe/  (kept)
├── classic_nlp/  # Classic NLP
│   ├── ask_faqs_chatbot/  (kept)
├── llm_apps/  # LLM applications
│   ├── ask_career_transition/
│   ├── ask_manim/
│   ├── ask_yhk/
└── utils/  # shared FAISS ingest helper; no project imports it yet
```

## Running Projects

Each project is independent and its README gives the exact commands. Use a conda env per bot (`ask_gst` and `ask_faqs_chatbot` have an `environment.yml`; the others install `requirements.txt` into the env). Typical entry points:

```bash
cd src/<category>/<project_name>
pip install -r requirements.txt

python ingest.py                 # ask_bharat: build the vectorstore first
streamlit run streamlit_main.py --server.fileWatcherType none   # ask_bharat, ask_gst, ask_floorplans
python main_driver.py            # ask_wikipedia
python app.py                    # ask_faqs_chatbot (Flask)
python agentic_rag_system.py "question"   # ask_finance; or streamlit run streamlit_main.py
python -m pytest test_<bot>.py   # offline test: ask_gst, ask_wikipedia, ask_faqs_chatbot, ask_floorplans
```

## Key Patterns

### RAG Pipeline (most projects follow this)
1. **Ingest**: Load text/PDF files (`ask_bharat` now reads a small text sample) → chunk → embed (HuggingFace `all-MiniLM-L6-v2`) → store in FAISS vectorstore
2. **Query**: Load FAISS vectorstore → retrieve candidates → (optional) cross-encoder rerank → pass to LLM → return answer

Advanced projects (ask_bharat) add a **reranking** step between retrieval and generation using a `CrossEncoder` from `sentence-transformers`.

### Language model (kept bots)
One setting, `LLM_PROVIDER`, picks `lmstudio` (local server, default) or `groq` (needs `GROQ_API_KEY`). The kept bots that call a language model hold it in their own `llm_settings.py` (`ask_floorplans`: under `src/`; `ask_yogasutra`: `config.py`), with `LMSTUDIO_BASE_URL`, `LMSTUDIO_MODEL` and `GROQ_MODEL` as overrides, read from the environment or a `.env` file. Embeddings stay local (sentence-transformers).

Archived bots do not have this setting. They call LM Studio directly, through `LMSTUDIO_BASE_URL` and `LMSTUDIO_MODEL`; in a few, the older script for the original provider stays beside the new one and is not run (each README says which).

## ask_bharat: Most Feature-Rich RAG UI

Has both a Streamlit UI (full-featured) and a Chainlit UI, on the same language model setting:
```bash
cd src/advanced_rag/ask_bharat

# Build FAISS vectorstore from PDFs
python ingest.py

# Streamlit UI: reranking and citations (recommended)
streamlit run streamlit_main.py --server.fileWatcherType none

# Chainlit UI
chainlit run chainlit_main.py
```

Key features of the Streamlit UI:
- **Conversational memory**: full multi-turn history sent to the LLM
- **Cross-encoder reranking**: FAISS retrieves 10 candidates → `ms-marco-MiniLM-L-6-v2` reranks → top 3 used
- **Hyperlinked citations**: LLM emits `[1]`, `[2]` markers; rendered as anchor links to reference cards
- **PDF download buttons**: each reference card has a download button for the source PDF

## ask_yogasutra: Most Feature-Complete Project

Has two RAG backends and a benchmark suite:
```bash
cd src/graph_rag/ask_yogasutra

# GraphRAG chatbot
streamlit run graphrag/streamlit_main_graphrag.py

# LinearRAG chatbot
streamlit run linearrag/streamlit_main_linearrag.py

# Benchmark testing
python tests/run_benchmark.py --list-configs
python tests/run_benchmark.py --config baseline_fast
python tests/run_benchmark.py --all

# Index management
python utils/manage_indices.py list
python utils/manage_indices.py clear all
```

Persisted indices are stored in `models/linearrag/` and `models/graphrag/` and auto-detected on subsequent runs (15 to 40x speedup).

## ask_manahprarupe: Fine-Tuning Project

Handles Marathi-language fine-tuning with multiple model options:
```bash
cd src/finetuning/ask_manahprarupe

# RAG over the Marathi files in data/
streamlit run streamlit_app.py       # RAG with the language model
streamlit run streamlit_muril.py     # MuRIL retrieval only, or the language model
streamlit run streamlit_i3cube.py    # retrieval only

# Fine-tuning scripts (GPU; requirements-finetune.txt; not run on the current pins)
python fine_tune_gemma3.py
python fine_tune_muril.py
python fine_tune_mt5.py
```

## Tech Stack Summary

| Layer | Technologies |
|-------|-------------|
| UI | Streamlit, Chainlit, Flask (ask_faqs_chatbot) |
| LLM server | LM Studio (default) or Groq, through the OpenAI-compatible API |
| LLM Orchestration | LangChain, LlamaIndex, LangGraph |
| Embeddings | HuggingFace sentence-transformers (`all-MiniLM-L6-v2`) |
| Reranking | sentence-transformers `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) |
| Vector Store | FAISS (local), ChromaDB, Pinecone |
| Graph Store | NetworkX; Neo4j only in an archived bot |
| Fine-tuning | PEFT/LoRA, Unsloth, HuggingFace Transformers |
| Data formats | TXT, PDF, JSON |
