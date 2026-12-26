# 🧠 Ask Vichar-Chitre Chatbot

**मानसिक मॉडेल्सवर आधारित मराठी चॅटबॉट**

A sophisticated AI chatbot specialized in Mental Models, built with Retrieval Augmented Generation (RAG) and fine-tuning capabilities. The chatbot can understand and respond to questions about cognitive biases, decision-making frameworks, and thinking patterns in Marathi language.

## 🌟 Features

- **🔍 RAG-powered responses**: Uses LlamaIndex and ChromaDB for intelligent document retrieval
- **🎯 Fine-tuning support**: LoRA-based fine-tuning using Unsloth for specialized responses
- **🇮🇳 Multilingual support**: Primarily designed for Marathi with English fallback
- **🚀 High-performance**: LM Studio locally (default) or the Groq API
- **💻 User-friendly UI**: Clean Streamlit interface with model selection
- **📊 Vector database**: Persistent ChromaDB storage for efficient retrieval

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Streamlit UI  │───▶│   RAG System     │───▶│  LM Studio/Groq │
│   (app.py)      │    │   (rag.py)       │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       
         │              ┌──────────────────┐              
         └─────────────▶│  Fine-tuner      │              
                        │  (fine_tune.py)  │              
                        └──────────────────┘              
                                 │                        
                        ┌──────────────────┐              
                        │   ChromaDB       │              
                        │   Vector Store   │              
                        └──────────────────┘              
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- CUDA-compatible GPU (recommended for fine-tuning)
- LM Studio (local, default) or a Groq API key ([Get it here](https://console.groq.com/))

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/ask-vichar-chitre-chatbot.git
   cd ask-vichar-chitre-chatbot
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Choose the language model**
   LM Studio is the default: load `openai/gpt-oss-20b` (or set `LMSTUDIO_MODEL`) and start its local server.
   For Groq instead, create a `.env` file (model names are in `llm_settings.py`):
   ```bash
   printf "LLM_PROVIDER=groq\nGROQ_API_KEY=your_groq_api_key_here\n" > .env
   ```

4. **Prepare your data**
   Create text files with mental models descriptions in Marathi and place them in a `data/` directory.

5. **Run the application**
   ```bash
   streamlit run streamlit_app.py     # RAG with the language model
   streamlit run streamlit_muril.py   # choice of MuRIL (retrieval only) or the language model
   streamlit run streamlit_i3cube.py  # retrieval only
   ```
   Press the initialize button in the sidebar first; it indexes the files in `data/`.

### Sample Data Format

Create text files with mental models in this format:

```
Confirmation Bias (पुष्टीकरण पूर्वाग्रह)

व्याख्या: आपल्या आधीच्या विश्वासांना बळकटी देणारी माहिती शोधणे आणि विरोधी माहितीकडे दुर्लक्ष करणे.

उदाहरणे:
1. राजकीय मते: फक्त त्याच न्यूज चॅनेल बघणे ज्या आपल्या राजकीय पक्षाला समर्थन देतात
2. गुंतवणूक: एखाद्या कंपनीबद्दल चांगले विचार असल्यास फक्त त्या कंपनीच्या चांगल्या बातम्या वाचणे

टाळण्याचे मार्ग:
- विरोधी मतांना देखील महत्त्व द्या
- विविध स्रोतांकडून माहिती घ्या
```

## 📚 Usage

### Basic RAG Chatbot

```python
from rag_gemma import RAGChatbot

# Initialize chatbot (builds the index in chroma_db/ on the first run)
chatbot = RAGChatbot(data_directory="./data")

# Ask questions in Marathi
result = chatbot.get_response("Inversion म्हणजे काय?")
print(result["answer"])
```

The index is reused on later runs: delete `chroma_db/` after changing the files in `data/`.

### Fine-tuning

The fine-tuning scripts (`fine_tune_*.py`, `finetune_module_*.py`) need a GPU and
`pip install -r requirements-finetune.txt`.

## 🎯 Example Questions

- `Sunk cost fallacy या mental model ला मराठीत काय म्हणातात आणि त्याचे उदाहरण द्या`
- `Confirmation bias बद्दल मराठीत सांगा`
- `Decision making मध्ये कोणते mental models वापरावे?`
- `Anchoring bias म्हणजे काय आणि ते कसे टाळावे?`

## 🔧 Configuration

- **Language model**: set in `llm_settings.py` (LM Studio by default, or Groq)
- **Embedding model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (in `rag_gemma.py`)
- **Vector Store**: ChromaDB, stored in `chroma_db/`

## 🧪 Testing

```bash
python -m pytest test_rag_gemma.py
python rag_evaluation.py   # evaluation on evaluation_set.csv, needs the language model
```

## 📁 Project Structure

```
ask_manahprarupe/
├── streamlit_app.py          # Streamlit UI
├── streamlit_muril.py        # Streamlit UI with a model choice
├── streamlit_i3cube.py       # Retrieval-only Streamlit UI
├── rag_gemma.py              # RAG chatbot using the language model
├── rag_muril.py              # Retrieval with MuRIL embeddings
├── llm_settings.py           # Language model provider and names
├── fine_tune_*.py            # Fine-tuning scripts
├── requirements.txt          # Python dependencies
├── requirements-finetune.txt # Extra dependencies for fine-tuning
└── data/                     # Documents to index
```


## References
- [MarathiNLP: l3cube-pune: ](https://github.com/l3cube-pune/MarathiNLP), datasets, models etc