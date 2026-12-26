import streamlit as st

from llm_settings import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, missing_key

from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import CSVLoader, BSHTMLLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Streamlit app setup
st.set_page_config(page_title="GST Query Bot", layout="centered")
st.title("🧾 GST FAQs Bot")
st.markdown("Ask your questions about **Goods and Services Tax (GST)** and get instant answers.")

if missing_key():
    st.error("GROQ_API_KEY is not set. Export it and restart the app.")
    st.stop()

# Prompt template for GST domain
prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a highly knowledgeable assistant in Indian Goods and Services Tax (GST).
Always answer only GST-related queries. If the question is outside GST, politely refuse to answer.

### Context:
{context}

### Question:
{question}

### Answer:
"""
)

@st.cache_resource(show_spinner="Setting up the knowledge base...")
def build_QnA_chain():
    # Load documents
    csv_docs = CSVLoader(file_path="./data/nlp_faq_engine_faqs.csv").load()
    html_docs = BSHTMLLoader(file_path="./data/cbic-gst_gov_in_fgaq.html", open_encoding="utf-8").load()
    # The HTML page loads as one long document; the embedding model reads only its start, so split it
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    documents = csv_docs + splitter.split_documents(html_docs)

    # Vector store with embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(documents, embeddings)
    retriever = vectorstore.as_retriever()

    # LM Studio (default) or Groq via the OpenAI-compatible endpoint (see llm_settings.py)
    llm = ChatOpenAI(
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        model=LLM_MODEL,
        temperature=0.0,
    )

    # Retrieval QA chain with prompt
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt_template}
    )
    return chain

# Load the chain once
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = build_QnA_chain()

# Question form
with st.form("gst_query_form"):
    question = st.text_area(" Ask a GST question", height=140)
    submitted = st.form_submit_button("🔍 Get Answer")
    if submitted and question.strip():
        with st.spinner("Thinking..."):
            try:
                response = st.session_state.qa_chain.invoke({"query": question})["result"]
                st.success(" Answer:")
                st.write(response)
            except Exception as e:
                st.error("Something went wrong while generating the answer.")
                st.exception(e)

st.markdown("---")
st.caption(f"Built with {LLM_MODEL}, LangChain, and Streamlit.")
