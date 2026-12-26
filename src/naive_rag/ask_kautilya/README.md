> **Archived:** kept for reference, not maintained.

# Ask Kautilya

Ask questions to Artha Shastra by Kautilya

**LangChain**

**Files:**

- ask_kautilya/
- data/ # Arthashastra documents (TXT, PDF, etc.)
- models/ # FAISS index, embedding model files, etc.
  - faiss_index
  - index.pkl
- bot_config.json # Configuration for embedding model and paths
- langchain_streamlit_main.py # Main Streamlit app

**Flow:**
User Query → MiniLM Embedding → FAISS Similarity Search → Top Chunks →
→ Model → Final Answer

**Model:** a local model in LM Studio (`LMSTUDIO_MODEL` names it), for both programs. For the Streamlit app,
`"MODEL_NAME": "Groq"` in `bot_config.json` with `GROQ_API_KEY` set uses Groq instead.

**Run:** `python -m streamlit run langchain_streamlit_main.py`

---

**LLamaIndex**

- fast Q&A powered by sentence-transformers/all-MiniLM-L6-v2
- Local embedding & vector search using LlamaIndex

**Files:**

- ask_kautilya/

  - data/ # Text files (Arthashastra)
  - model/ # Persistent vector index files
  - `llamaindex_cmd_main.py` # Main chatbot script

- Embeddings- sentence-transformers/all-MiniLM-L6-v2
- Terminal UI rich

Dependencies:
`pip install -r requirements.txt`

Run:
`python llamaindex_cmd_main.py`


[Demo Video (cmd)](./demo_video_cmd.mp4)
[Demo Video (UI)](./demo_video_UI.mp4)