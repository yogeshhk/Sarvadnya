# Usage (from this folder): streamlit run streamlit_main.py --server.fileWatcherType none
# Asks the index built by document_parser.py and then multimodal_embeddings.py.

import asyncio

import streamlit as st

from agentic_rag_system import FinancialRAGAgent
from llm_settings import LLM_MODEL, missing_key
from multimodal_embeddings import MultiModalVectorStore


@st.cache_resource
def load_store():
    return MultiModalVectorStore()


def ask(store, question):
    # A new agent for each question: its client belongs to the event loop that asyncio.run opens and closes
    return asyncio.run(FinancialRAGAgent(store).process_query(question))


def main():
    st.set_page_config(page_title="Ask Finance")
    st.title("Ask Finance")
    st.sidebar.caption(f"Model: {LLM_MODEL}")
    if missing_key():
        st.error("LLM_PROVIDER is groq, but GROQ_API_KEY is not set.")
        st.stop()

    store = load_store()
    st.sidebar.caption(f"Chunks in the index: {store.collection.count()}")
    if store.collection.count() == 0:
        st.warning("The index is empty. Run document_parser.py and then multimodal_embeddings.py.")
        st.stop()

    messages = st.session_state.setdefault("messages", [])
    for m in messages:
        st.chat_message(m["role"]).write(m["content"])

    if question := st.chat_input("Ask about the report"):
        st.chat_message("user").write(question)
        messages.append({"role": "user", "content": question})
        with st.spinner("Reading the report..."):
            try:
                result = ask(store, question)
            except Exception as e:
                st.error(f"No answer: {e}")
                return
        messages.append({"role": "assistant", "content": result["answer"]})
        st.chat_message("assistant").write(result["answer"])
        with st.expander("Retrieved passages"):
            for chunk in result["retrieved_chunks"]:
                st.caption(f"{chunk['metadata']['content_type']}, {chunk['metadata'].get('source_file', '')}")
                st.text(" ".join(chunk["content"].split())[:600])
        for query in result["sql_queries"]:
            st.code(query["query"], language="sql")


if __name__ == "__main__":
    main()
