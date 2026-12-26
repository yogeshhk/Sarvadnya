# Usage (from this folder): python main_driver.py ["your question"]
# Ingests data/pg132.txt and answers through a local model in LM Studio.
# The older cmd_main.py beside this one uses 2023 APIs and is kept for reference.

import os
import sys

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

docs = TextLoader("data/pg132.txt", encoding="utf-8").load()
chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs)
db = FAISS.from_documents(chunks, HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
                                                        model_kwargs={"device": "cpu"}))
print(f"Indexed {len(chunks)} chunks")

llm = ChatOpenAI(base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"), api_key="lm-studio",
                 model=os.getenv("LMSTUDIO_MODEL", "openai/gpt-oss-20b"), max_tokens=2048)

question = sys.argv[1] if len(sys.argv) > 1 else "What does Sun Tzu say about knowing the enemy and yourself?"
sources = db.similarity_search(question, k=4)
context = "\n\n".join(d.page_content for d in sources)
answer = llm.invoke(f"Answer using only this context.\n\nContext:\n{context}\n\nQuestion: {question}").content
print(f"Question: {question}\nAnswer: {answer}")
for d in sources:
    print("Source:", " ".join(d.page_content.split())[:100])
