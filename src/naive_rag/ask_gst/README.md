# Building a GST FAQs App

Goods and Services Tax (GST) in India is complex, and it’s hard for users to find consistent answers. This chatbot simplifies access to GST-related answers using RAG (Retrieval Augmented Generation), enabling natural language queries on structured and unstructured data.

### GST FAQs Chatbot using RAG + LM Studio (or Groq)

RAG (Retrieval-Augmented Generation) based chatbot that answers Indian GST-related queries using a multi-format knowledge base: structured (CSV) and unstructured (HTML) files.

- Knowledge Base Creation (R): build_QnA_chain() loads GST FAQs from .csv and .html
- Documents are chunked → embedded using MiniLM → indexed using FAISS
- Query Execution (RA(G)): Prompt and context are sent to the language model to generate a natural, contextual answer

### Commands

```bash
conda env create -f environment.yml
conda activate ask_gst
streamlit run streamlit_main.py
```

The language model is LM Studio by default (load `openai/gpt-oss-20b`, or set `LMSTUDIO_MODEL`, and start its local
server). For Groq set `LLM_PROVIDER=groq` and `GROQ_API_KEY` in `.env`. Model names are in `llm_settings.py`. A hosted
deployment cannot reach a local LM Studio, so it needs the Groq setting.

## Demo
Here is a sneak peak of my GST Query Bot, designed to tackle all your GST-related questions effortlessly.
<a href="{https://www.youtube.com/watch?v=K2EmEzVtOZ0}" title="GST FAQ - YouTube"><img src="{https://www.youtube.com/watch?v=K2EmEzVtOZ0}" alt="GST FAQ - YouTube" /></a>

[LinkedIn Post](https://www.linkedin.com/posts/yogeshkulkarni_gst-bot-huggingface-activity-7093395645473972224-O3Y8/)

[Demo Video Aug 2023](./demo_video_aug2023.mp4)
[Demo Video July 2025](./demo_video_jul2025.mp4)
<!-- https://github.com/user-attachments/assets/2d4e2041-4861-4658-a51e-f82beee5b812 -->
