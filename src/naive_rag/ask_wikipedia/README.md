# Wikipedia Bot

QnA bot on Wikipedia using LangChain, HuggingFace embeddings, ChromaDB, and a local model in LM Studio (or Groq).

## Features

- LM Studio by default, Groq optional; provider and model names in `llm_settings.py`.
- Uses **LangChain’s WikipediaLoader** to fetch articles for configurable topics.
- Chunks articles with `RecursiveCharacterTextSplitter` (800 tokens, 400 overlap).
- Embeds chunks with **HuggingFace** `sentence-transformers/all-MiniLM-L6-v2`.
- Persists embeddings in **ChromaDB** for fast semantic search across runs.
- Retrieves top candidates using **MMR** (Maximal Marginal Relevance) to reduce redundancy.
- Answers questions through the OpenAI-compatible API via `langchain-openai`.
- Prints up to 2 unique Wikipedia source links per answer.

## Installation

```bash
pip install -r requirements.txt
```

## Language model

By default the bot talks to LM Studio: load `openai/gpt-oss-20b` (or set `LMSTUDIO_MODEL` to the model you have)
and start its local server. To use Groq instead, put this in `.env`:

```bash
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
```

## Run

```bash
python main_driver.py
```

The first run downloads the articles and can take several minutes, because Wikipedia limits the request rate.
Set `WIKIPEDIA_USER_AGENT` (for example `my-bot/1.0 (my contact URL)`) for a higher limit. Later runs reuse
`vectorstore/`; delete that folder to fetch the articles again.

## Reference
https://python.langchain.com/docs/integrations/document_loaders/wikipedia/
