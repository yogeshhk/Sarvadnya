# Usage (from this folder): python main_driver.py ["your question"]
# Ingests data/pg132.txt and answers through a local model in LM Studio.
# The older cmd_main.py beside this one uses 2023 APIs and is kept for reference.

import os
import re
import sys

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

def own_text(book):
    """Sun Tzu's text: from the first chapter on, without the translator's [bracketed] commentary."""
    start = list(re.finditer(r"(?m)^Chapter I\. ", book))[-1].start()
    text, removed = book[start:book.index("*** END")], 1
    while removed:
        # The length cap stops a mismatched bracket in the file from swallowing whole chapters
        text, removed = re.subn(r"\[[^\[\]]{0,1500}\]", "", text)
    return text


docs = TextLoader("data/pg132.txt", encoding="utf-8").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={"device": "cpu"})
# Two indexes: the commentary crowds out many of Sun Tzu's own lines, but helps other questions
indexes = [FAISS.from_documents(splitter.split_documents(d), embeddings)
           for d in ([Document(page_content=own_text(docs[0].page_content), metadata=docs[0].metadata)], docs)]
print(f"Indexed {sum(db.index.ntotal for db in indexes)} chunks")

llm = ChatOpenAI(base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"), api_key="lm-studio",
                 model=os.getenv("LMSTUDIO_MODEL", "openai/gpt-oss-20b"), max_tokens=2048)

question = sys.argv[1] if len(sys.argv) > 1 else "What does Sun Tzu say about knowing the enemy and yourself?"
sources = [d for db in indexes for d in db.similarity_search(question, k=3)]
context = "\n\n".join(d.page_content for d in sources)
answer = llm.invoke(f"Answer using only this context.\n\nContext:\n{context}\n\nQuestion: {question}").content
print(f"Question: {question}\nAnswer: {answer}")
for d in sources:
    print("Source:", " ".join(d.page_content.split())[:100])
