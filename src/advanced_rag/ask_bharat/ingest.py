from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = TextLoader("data/sample_ancient_india.txt", encoding="utf-8")
docs = loader.load()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# The sample is organised in short headed sections, so split at blank lines first and keep
# each chunk within what the embedding model reads.
splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=0)
docs_split = splitter.split_documents(docs)

print(f"Split into {len(docs_split)} chunks")

db = FAISS.from_documents(docs_split, embeddings)
db.save_local("vectorstore/db_faiss")
print("✅ Vectorstore saved!")
