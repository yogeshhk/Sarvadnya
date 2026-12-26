# Bot scores

Run on 2026-12-25 and 2026-12-26 on each bot's `questions.jsonl`, in the `genai` env, with LM Studio
(`qwen/qwen3-1.7b`; on the second day on the CPU only). Judged by reading each answer against the bot's source (a manual
check, no eval script), so treat it as a small smoke test.

| Bot | Questions run | Pass | How judged | Main failure |
|---|---|---|---|---|
| `ask_faqs_chatbot` (tf-idf, no language model) | 3 | 3 | answer is the matching FAQ entry | none seen; the spaCy vectorizer gave a less apt entry for a lost card |
| `ask_bharat` | 3 | 3 | against `data/sample_ancient_india.txt` | none seen; slow, 70 to 110 s per answer |
| `ask_yogasutra` (LinearRAG, full graph) | 3 | 3 | against the sutras named in the answer | none seen; 8 to 16 s per answer |
| `ask_finance` (report text read with pypdf) | 3 | 3 | against the retrieved passages | none seen; slow, 214 to 663 s per answer on a busy CPU |
| `ask_wikipedia` | 3 | 2 | against the retrieved passages | few-shot learning: retrieval missed, answered "I don't know" |
| `ask_gst` | 3 | 1 | against the answer in `data/nlp_faq_engine_faqs.csv` | two answers contradict or garble the FAQ entry |

Archived bots, 2026-12-26, with **Groq** (`openai/gpt-oss-20b`) in place of LM Studio, through a temporary wrapper; test
questions, not `questions.jsonl`. The bots' own LM Studio setting was not exercised.

| Bot | Questions run | Pass | How judged | Main failure |
|---|---|---|---|---|
| `ask_suntzu` | 2 | 1 | against `data/pg132.txt` | "know the enemy and know yourself": retrieval missed the well-known passage, so the answer is partial |
| `ask_graph` | 3 | 3 | against `sample_data.xlsx` | none seen, but the sheet has 5 rows and all are retrieved each time |
| `ask_text2star` | 4 | 4 | against the sheets in `data/` | none after a fix: the stored answers were being dropped from the index |

Not scored yet: `ask_floorplans`, `ask_manahprarupe`, and `ask_yogasutra` with GraphRAG.
