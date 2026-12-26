import os
import time
from types import SimpleNamespace

from llm_settings import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, missing_key

import requests
import wikipedia
from langchain_community.document_loaders import WikipediaLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


def _get_when_allowed(*args, **kwargs):
    """requests.get that waits and retries while Wikipedia answers HTTP 429 (too many requests)."""
    while True:
        response = requests.get(*args, **kwargs)
        if response.status_code != 429:
            return response
        wait = int(response.headers.get("retry-after", 30))
        print(f"Wikipedia rate limit: waiting {wait} s")
        time.sleep(wait)


# Wikipedia limits the library's default user agent heavily. Set WIKIPEDIA_USER_AGENT with your own
# contact (URL or email) for a higher limit, as Wikimedia asks.
wikipedia.set_user_agent(os.getenv("WIKIPEDIA_USER_AGENT", "ask-wikipedia-bot/1.0 (RAG demo)"))
wikipedia.wikipedia.requests = SimpleNamespace(get=_get_when_allowed)

# HuggingFace embeddings (matches model used in other projects)
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# The index is built once and reused; delete vectorstore/ to fetch the articles again
db = Chroma(persist_directory="./vectorstore", embedding_function=embedding)
if not db.get(limit=1)["ids"]:
    # Load Wikipedia topics
    topics = ["Machine Learning", "Deep Learning", "Neural Networks"]
    docs = []
    for topic in topics:
        docs += WikipediaLoader(query=topic, load_max_docs=10).load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=400)
    chunks = text_splitter.split_documents(docs)
    print(f"Loaded {len(docs)} documents and split into {len(chunks)} chunks.")
    db.add_documents(chunks)

retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": 2, "fetch_k": 10})

# LM Studio (default) or Groq, both through the OpenAI-compatible API (see llm_settings.py)
if missing_key():
    raise EnvironmentError("GROQ_API_KEY is not set. Export it before running.")

llm = ChatOpenAI(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
    model=LLM_MODEL,
    temperature=0.7,
    max_tokens=2048,  # reasoning models spend part of this before the answer
)


def ask_question(question: str):
    retrieved_docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    messages = [
        SystemMessage(content=(
            "Answer the question using only the provided context. "
            "Be concise and accurate. If the answer is not in the context, say you don't know."
        )),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
    ]

    response = llm.invoke(messages)
    print(f"\nQuestion: {question}")
    print(f"Answer: {response.content}\n")

    # Show up to 2 unique source links
    unique_links: list[str] = []
    seen: set[str] = set()
    for doc in retrieved_docs:
        src = doc.metadata.get("source", "Wikipedia")
        if src not in seen:
            seen.add(src)
            unique_links.append(src)
        if len(unique_links) == 2:
            break

    print("Sources:")
    for link in unique_links:
        print(f"  - {link}")


# ask_question("What is a gradient boosted tree?")
# ask_question("When was the transformer invented?")
# ask_question("What technology underpins large language models?")
ask_question("What is multimodal learning?")
ask_question("What is few-shot and zero-shot learning?")
ask_question("What is a neural network?")

