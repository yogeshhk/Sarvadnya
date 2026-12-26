# TODO: Sarvadnya

Open actions only. Plan (author, 2026-12-24): repair the bots worth keeping, archive the rest. No new framework.

Kept: `ask_yogasutra`, `ask_bharat`, `ask_gst`, `ask_manahprarupe`, `ask_finance`, `ask_floorplans`, `ask_wikipedia`,
`ask_faqs_chatbot`. All others are archived; each bot sits in its approach folder.

## Every bot: data and end-to-end run
Goal (author, 2026-12-25): every bot, kept and archived, has free data and shows inference end to end. Run on the CPU
only (author, 2026-12-26), with LM Studio and a small model (`qwen/qwen3-1.7b`), when no other heavy job is running: on
2026-12-26 a shared CPU made one answer take 4 to 11 minutes. Groq (`openai/gpt-oss-20b`) is approved for this testing
and answers in seconds, but its free tier allows 100 requests a day per model. Redirect the client at run time and keep
the LM Studio default. Results are in `docs/bot_scores.md`; no archived bot has yet been run on LM Studio itself.

- [ ] First check that LM Studio obeys `max_completion_tokens`, which `ChatOpenAI(max_tokens=...)` sends. If not, pass
      `extra_body={"max_tokens": 2048}` in `ask_suntzu`, `ask_faqs`, `ask_kautilya` and `ask_career_transition`.
      `ask_almanack`, `ask_essays` and `ask_bharat` set no limit at all.
- [ ] `ask_biomedical`: the graph mode needs `neo4j` (not installed) and a running server; the general modes work.
- [ ] `ask_manim`: rendering needs `manim` and ffmpeg (not installed); the code generation works.
- [ ] `ask_suntzu`: retrieval misses the "know the enemy and know yourself" passage; try larger chunks or more of them.
- [ ] `ask_floorplans`: `answer_question` adds amenities (wardrobes, fixtures) that are not in the stored plan; tighten its
      prompt.
- [ ] `ask_yogasutra`: GraphRAG has still not answered. Building its index makes about one model call per node (195 on the
      full graph), over the Groq daily limit: use LM Studio, or a graph cut to the first 14 sutras, enough for two of the
      three questions. Then the benchmark (`python tests/run_benchmark.py --config baseline_fast`).
- [ ] `ask_manahprarupe`: needs the embedding model `paraphrase-multilingual-MiniLM-L12-v2` (471 MB, Apache 2.0), which is
      not on this machine; not downloaded (author, 2026-12-26). If downloaded later, press "Process Data" and ask the three questions.
- [ ] `ask_almanack`: Streamlit page not run. `test_Ollama.py` fails on import (it expects names no longer in `config.py`).
- [ ] `ask_finance`: run `document_parser.py`. It downloads Docling models (sizes and licences in its README; needs the
      author's yes). The new `streamlit_main.py` was checked with a stand-in answer only.
- [ ] Chainlit pages of `ask_bharat`, `ask_gandharva`, `ask_medicine`: Chainlit 1.0.200 in `genai` does not import; needs
      2.12.0.
- [ ] `ask_dataframe`: the Rasa mode (`USE_RASA=1`) needs `rasa`, not installed. The default mode needs nothing.
- [ ] The rewritten `requirements.txt` files have not been installed fresh.

## Data first
- [ ] `ask_yogasutra`: `data/graph.json` and `graph_orig.json` are tracked (author, 2026-12-25); keep them. The source of the word-for-word glosses is still unknown.
- [ ] Decide on removing `ask_essays/data/pg132.txt`, which the bot does not read.
- [ ] Decide on data whose licence is unknown: the GST files in `ask_gst` and `ask_faqs`, `ask_manim`'s manimation file,
      `ask_kautilya`'s translation (edition not confirmed), `ask_yhk`'s Titanic CSV. Replace, remove or keep.
- [ ] Documents that claim copyright or carry no permission were removed and are listed in `src/SOURCES.md`.

## Dependency alerts (author, 2026-12-25; later, can run beside other work)
- [ ] `chromadb`: the bots use it only embedded. Never run `chroma run`. Upgrade when a patched release appears.
- [ ] `ask_manahprarupe` fine-tuning: scripts and their UIs not installed or run (`requirements-finetune.txt`); the
      `SFTTrainer` calls may need porting to the current `trl`. Needs a GPU, so not possible under the CPU rule.

## Front page
- [ ] Add GitHub topics.
