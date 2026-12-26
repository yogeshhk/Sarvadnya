import json
import os
from dotenv import load_dotenv

import streamlit as st
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import BSHTMLLoader, CSVLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from streamlit_chat import message


class MyFAQsBot:
    def __init__(self, config_json):
        self.app_name = config_json['APP_NAME']
        self.files_paths = config_json['FILES_PATHS']
        self.docs_index = config_json['DOCS_INDEX']
        self.faiss_store_pkl = config_json['FAISS_STORE_PKL']
        self.model_name = config_json['MODEL_NAME']
        self.model_path = "./models/llama-7b.ggmlv3.q4_0.bin"

    def get_model(self):
        if self.model_name == "LMStudio":
            return ChatOpenAI(base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"), api_key="lm-studio",
                              model=os.getenv("LMSTUDIO_MODEL", "openai/gpt-oss-20b"), temperature=0, max_tokens=2048)
        elif self.model_name == "Llama2":
            from langchain_community.llms import LlamaCpp
            return LlamaCpp(model_path=self.model_path)
        elif self.model_name == "Groq":
            from langchain_groq import ChatGroq
            return ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"))
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")

    def generate_chain(self):
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
                                           model_kwargs={"device": "cpu"})
        # The index sits in the folder of DOCS_INDEX, in the format of FAISS.save_local
        index_dir = os.path.dirname(self.docs_index)
        if os.path.isfile(os.path.join(index_dir, "index.faiss")):
            # allow_dangerous_deserialization=True: the index is written by this script, not untrusted
            store = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
        else:
            documents = []
            for p in self.files_paths:
                if p.lower().endswith('.csv'):
                    loader = CSVLoader(file_path=p, encoding="utf-8", csv_args={"skipinitialspace": True})
                elif p.lower().endswith('.pdf'):
                    loader = PyPDFLoader(file_path=p)
                elif p.lower().endswith('.txt'):
                    loader = TextLoader(file_path=p, encoding="UTF-8")
                elif p.lower().endswith('.html'):
                    loader = BSHTMLLoader(file_path=p, open_encoding="utf-8")
                else:
                    st.write(f"Unsupported file type: {p}")
                    continue
                documents += loader.load()

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=30)
            docs = text_splitter.split_documents(documents=documents)
            print(f"data has {len(docs)} documents")

            store = FAISS.from_documents(docs, embeddings)
            store.save_local(index_dir)

        db_as_retriever = store.as_retriever()
        llm = self.get_model()
        chain = RetrievalQA.from_chain_type(llm=llm, retriever=db_as_retriever, verbose=False, chain_type="stuff")
        return chain

    def run_ui(self):
        st.set_page_config(page_title=self.app_name, page_icon=":robot:")
        st.header(self.app_name)

        if "chain" not in st.session_state:
            st.session_state["chain"] = self.generate_chain()

        chain = st.session_state["chain"]

        if "generated" not in st.session_state:
            st.session_state["generated"] = []

        if "past" not in st.session_state:
            st.session_state["past"] = []

        user_input = st.text_input("You: ", "<type here>", key="input")
        prev_input = "<type here>"

        if prev_input != user_input:
            prev_input = user_input
            result = chain.invoke({"query": user_input})
            st.session_state.past.append(user_input)
            st.session_state.generated.append(result['result'])

        if st.session_state["generated"]:
            for i in range(len(st.session_state["generated"]) - 1, -1, -1):
                message(st.session_state["generated"][i], key=str(i))
                message(st.session_state["past"][i], is_user=True, key=str(i) + "_user")


def read_config(file_path="bot_config.json"):
    """Read the settings; relative paths in the file are taken from the file's own folder."""
    load_dotenv()
    with open(file_path) as f:
        data = json.load(f)
    base = os.path.dirname(os.path.abspath(file_path))
    for key in ("DOCS_INDEX", "FAISS_STORE_PKL"):
        data[key] = os.path.join(base, data[key])
    data["FILES_PATHS"] = [os.path.join(base, p) for p in data["FILES_PATHS"]]
    return data


if __name__ == "__main__":
    config = read_config()
    bot = MyFAQsBot(config)
    bot.run_ui()
