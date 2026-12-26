# Usage (from this folder): python ingest.py, then python cmd_main.py ["your question"]
# Answers through a local model in LM Studio.

import os
import sys

from langchain_openai import ChatOpenAI

from ingest import load_vectorstore

llm = ChatOpenAI(base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"), api_key="lm-studio",
                 model=os.getenv("LMSTUDIO_MODEL", "openai/gpt-oss-20b"))
store = load_vectorstore()


def ask(question: str):
    sources = store.similarity_search(question, k=3)
    context = "\n\n".join(d.page_content for d in sources)
    answer = llm.invoke(f"Answer using only this context.\n\nContext:\n{context}\n\nQuestion: {question}").content
    print(f"Question: {question}\nAnswer: {answer}")
    for d in sources:
        print("Source:", " ".join(d.page_content.split())[:100])


if len(sys.argv) > 1:
    ask(sys.argv[1])
else:
    while (query := input("Ask something (or 'exit'): ")).lower() not in ["exit", "quit"]:
        ask(query)
