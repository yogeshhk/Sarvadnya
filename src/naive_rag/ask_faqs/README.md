> **Archived:** kept for reference, not maintained.

# FAQs Bot Generator

A custom FAQs Bot Generator, driven by `bot_config.json`. It runs on a local model in LM Studio
(`"MODEL_NAME": "LMStudio"`, with `LMSTUDIO_MODEL` naming the model); `Groq` and `Llama2` can be chosen instead.
Relative paths are taken from the folder of the config file.

```
{
  "APP_NAME": "MyApp",
  "MODEL_NAME": "LMStudio",
  "DOCS_INDEX":"/fullpath/to/docs.index",
  "FAISS_STORE_PKL":"/fullpath/to/faiss_store.pkl",
  "FILES_PATHS": [
    "/fullpath/to/file1.csv",
    "/fullpath/to/file2.txt",
    "/fullpath/to/file3.pdf"
  ]
}
```

**Files:**
`streamlit_main.py` - Main chatbot UI and logic
`bot_config_wizard.py` - GUI to create/update bot_config.json
`bot_config.json` - Stores bot settings and paths
`models/index.faiss`, `models/index.pkl` - FAISS index and its texts (auto-generated in the folder of `DOCS_INDEX`; delete them after changing the data files)
`data/*.html, *.csv, etc.` - Your source knowledge documents

## Flow (in short)

Load config.json → Load/Create FAISS Index from docs → Embed with MiniLM → Connect to the LLM → Build RetrievalQA → Streamlit UI → Ask questions → Get answers

- Run `bot_config_wizard.py` → model, data files, and model storage path.
- Run `streamlit run streamlit_main.py --server.fileWatcherType none`:
  - Bot ingests files, builds index
  - Starts chatbot using the chosen model

[Demo Video](./demo_video.mp4)

<!-- https://github.com/user-attachments/assets/6b7664a7-22f7-4836-a2d1-c1cea08dd0cd -->
