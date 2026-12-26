# Draft replies to GitHub issues

Drafts for the author to edit and post. Nothing has been posted. Reviewed against the local code, which should be
pushed before posting.

## #90: Ask Yogasutra, make it abstract for any text

Asks: graph generation, RAG and human-in-the-loop corrections for any text, not only the Yoga Sutra.

Still applies: yes, mostly. The chatbots accept an uploaded graph JSON (`elements` with `nodes` and `edges`), and the
graph viewer edits nodes and connections. There is no step that builds a graph from plain text, and the titles and
prompts still say Yoga Sutra. Small fix made: a node with none of the sutra fields is now indexed by its `text` field
(`utils/citation.py`; not run live).

Draft reply:

> Partly there. You can upload your own graph JSON (`elements.nodes` and `elements.edges`); give each node an `id`
> and a `text` field. The graph viewer lets you correct nodes and connections by hand. Still missing: building the
> graph from raw text, and removing the Yoga Sutra wording from the screens. Keeping this open for those.

## #91: Ask Yogasutra, GraphRAG

Asks: GraphRAG with LangChain or LlamaIndex, Gemma and Neo4j.

Still applies: largely answered. `graphrag/graphrag_backend.py` uses LlamaIndex `KnowledgeGraphIndex` with an
in-memory `SimpleGraphStore` and a model served by LM Studio or Groq. No Neo4j. One gap: the hand-made edges of the
input graph only go into node metadata, not into the graph store, which holds the triplets the model extracts. No
change made, as fixing this changes retrieval and needs a live run. In the local run of 2026-12-25, GraphRAG timed
out before the timeout was raised, so it is not confirmed end to end.

Draft reply:

> GraphRAG is in `src/graph_rag/ask_yogasutra/graphrag`, built with LlamaIndex and an in-memory graph store, with
> LM Studio or Groq as the model (set `LMSTUDIO_MODEL` to use a Gemma model). Neo4j is not used, to keep setup small.
> Two things are open: loading the curated edges of the sutra graph into the graph store, and a full test run. Keeping
> this open for those.

## #148: Ask Manahprarupe, fine-tune an LLM on Marathi data

Asks: fine-tune a small model on Marathi data (TinyStories Regional, Gemma 3 and Indic model references).

Still applies: yes. The `fine_tune_*.py` and `finetune_module_*.py` scripts exist but have not been run on the current
package versions, and `alpaca_marathi.jsonl` is only a handful of records from one source file. Small fix made: in
`fine_tune_gemma3.py` the padding is now left out of the loss (not run).

Draft reply:

> The scripts are in `src/finetuning/ask_manahprarupe` (Gemma 3 270M with LoRA, plus MuRIL and mT5 variants), and the
> app answers from the Marathi text by retrieval. A tested fine-tune is still to do: the dataset is very small and the
> scripts need a run on current library versions. Help is welcome, especially with a larger, freely licensed Marathi
> dataset.
