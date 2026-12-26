
# Usage: streamlit run streamlit_main.py --server.fileWatcherType none

import streamlit as st
import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA

# Suppress the torch.classes warning
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Define vectorstore directory directly (avoid config import issues)
VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "vectorstore")

st.set_page_config(page_title="Ask Poor Richard's Almanack")

st.title("Ask Poor Richard's Almanack")
st.markdown("Ask about Benjamin Franklin's The Way to Wealth. Runs on a local model in LM Studio.")

# Load vectorstore (FAISS index) using the new format
@st.cache_resource
def load_vectorstore():
    try:
        # Check if vectorstore directory exists
        if not os.path.exists(VECTORSTORE_DIR):
            st.error(f"Vectorstore directory not found: {VECTORSTORE_DIR}")
            st.error("Please run the ingestion script first!")
            return None
        
        # Check if the required files exist
        index_file = os.path.join(VECTORSTORE_DIR, "index.faiss")
        pkl_file = os.path.join(VECTORSTORE_DIR, "index.pkl")
        
        if not os.path.exists(index_file) or not os.path.exists(pkl_file):
            st.error(f"Required vectorstore files not found:")
            st.error(f"Looking for: {index_file} and {pkl_file}")
            st.error("Please run the ingestion script first!")
            return None
        
        # Load embeddings (must match the one used during ingestion)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Load FAISS vectorstore
        # allow_dangerous_deserialization=True is safe here because the FAISS
        # index is generated locally by ingest.py and never received from
        # an untrusted source. Remove this flag if loading externally-supplied indices.
        store = FAISS.load_local(
            VECTORSTORE_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )
        
        st.success(f"Vectorstore loaded successfully from {VECTORSTORE_DIR}")
        st.info(f"Found files: index.faiss, index.pkl")
        return store
        
    except Exception as e:
        st.error(f"Error loading vectorstore: {e}")
        st.error("Make sure you have run the ingestion script first!")
        return None

# Load vectorstore
store = load_vectorstore()

if store is not None:
    # Load the local model served by LM Studio
    try:
        llm = ChatOpenAI(base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"), api_key="lm-studio",
                         model=os.getenv("LMSTUDIO_MODEL", "openai/gpt-oss-20b"))
        
        # Setup Retrieval QA chain
        qa = RetrievalQA.from_chain_type(
            llm=llm, 
            retriever=store.as_retriever(search_kwargs={"k": 3})  # Return top 3 similar documents
        )
        
        # User Input
        query = st.text_input("Ask your question:")
        
        if query:
            with st.spinner("Thinking..."):
                try:
                    result = qa.invoke({"query": query})
                    st.markdown("### Answer")
                    st.write(result['result'])
                    
                    # Optional: Show source documents
                    with st.expander("View Source Documents"):
                        docs = store.similarity_search(query, k=3)
                        for i, doc in enumerate(docs, 1):
                            st.markdown(f"**Source {i}:**")
                            st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
                            st.json(doc.metadata)
                            st.markdown("---")
                            
                except Exception as e:
                    st.error(f"Error processing query: {e}")
                    
    except Exception as e:
        st.error(f"Error initializing the language model: {e}")
        st.error("Check that the LM Studio server is running.")
        
else:
    st.warning("Vectorstore not loaded. Please run the ingestion script first!")
    st.code("python ingest.py")