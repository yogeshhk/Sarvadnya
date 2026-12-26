# Chatbots by approach

Each bot is self-contained. **Kept** bots are the repaired ones; **archived** bots stay as they are. The repository is parked (see the top README).

## [Naive RAG](./naive_rag)

Chunk, embed, retrieve, answer.

### [Ask Almanack](./naive_rag/ask_almanack) (archived)
Ask Poor Richard's Almanack (Franklin, The Way to Wealth). [LinkedIn Post](https://www.linkedin.com/posts/yogeshkulkarni_chatgpt-gpt-almanack-activity-7049347401723125762-nXbp/)

### [Ask FAQs](./naive_rag/ask_faqs) (old: generate faq bot) (archived)
A custom FAQs Bot Generator, Bot making Bot

### [Ask Gandharva](./naive_rag/ask_gandharva) (archived)
Indian Music Bot by mrajsingh

### [Ask GST](./naive_rag/ask_gst) (kept)
A GST FAQs app with Streamlit, LangChain, HuggingFace embeddings and FAISS, on a local model (LM Studio) or Groq. [LinkedIn Post](https://www.linkedin.com/posts/yogeshkulkarni_gst-bot-huggingface-activity-7093395645473972224-O3Y8/)

### [Ask Kautilya](./naive_rag/ask_kautilya) (archived)
Arthashastra by Chanakya

### [Ask Medicine](./naive_rag/ask_medicine) (archived)
Based on medical pdf, a simple RAG system

### [Ask Essays](./naive_rag/ask_essays) (archived)
Ask questions to essays by Emerson

### [Ask Sun Tzu](./naive_rag/ask_suntzu) (archived)
Ask questions to Art of War by Sun Tzu

### [Ask WikiPedia](./naive_rag/ask_wikipedia) (kept)
QnA bot on Wikipedia using LangChain and ChromaDB, on a local model (LM Studio) or Groq, a simple RAG system

## [Advanced RAG](./advanced_rag)

Retrieval with a reranking step before the answer.

### [Ask Bharat](./advanced_rag/ask_bharat) (kept)
Based on Twitter storm by Chinmay Bhandari, a simple RAG system

### [Ask Floorplans](./advanced_rag/ask_floorplans) (kept)
Semantic storage, retrieval and AI-powered manipulation of architectural floor plans using RAG and natural language

## [Graph RAG](./graph_rag)

Answers that use a graph of entities and links.

### [Ask Biomedical](./graph_rag/ask_biomedical) (archived)
Chat interface to GPT, BioGPT, and Falcon (7B) models over medical/biomedical text

### [Ask Graph](./graph_rag/ask_graph) (archived)
Intelligent chatbot over Excel data combining dense embeddings, graph search (NetworkX) and a vector DB (ChromaDB)

### [Ask Yogasutra](./graph_rag/ask_yogasutra) (kept)
Yogasutra by Patanjali — GraphRAG + LinearRAG backends with a benchmark suite

## [Agentic RAG](./agentic_rag)

A language model plans the retrieval steps.

### [Ask Finance](./agentic_rag/ask_finance) (kept)
Multi-modal agentic RAG system for financial documents — text, tables, charts and images from reports and earnings statements

## [Structured data](./structured_data)

Natural-language questions on tables, databases and paired data.

### [Ask DataFrame](./structured_data/ask_dataframe) (archived)
Natural language queries answered from a tabular/CSV data-frame (e.g. "What is the population of China?")

### [Ask Text2Star](./structured_data/ask_text2star) (archived)
Generic RAG framework fetching responses across paired data formats — docs, code, SQL and testcases

## [Fine-tuning (SFT)](./finetuning)

Supervised fine-tuning of a model on own data.

### [Ask Manahprarupe](./finetuning/ask_manahprarupe) (kept)
Marathi-language chatbot on mental models — RAG and fine-tuning (BLOOM, mT5, MuRIL, Gemma3)

## [Classic NLP](./classic_nlp)

Matching a question to the nearest known one.

### [Ask FAQs Chatbot](./classic_nlp/ask_faqs_chatbot) (kept)
Simple question-answer chatbot framework using pluggable similarity vectorizers to match a query to its answer

## [LLM applications](./llm_apps)

Prompting and code generation, without a retrieval pipeline.

### [Ask Career Transition](./llm_apps/ask_career_transition) (archived)
A Guided LLM based chatbot for Career Transition to Data Science

### [Ask Manim](./llm_apps/ask_manim) (archived)
Generate Maths Animation videos using python library Manim by giving prompts

### [Ask YHK AMA](./llm_apps/ask_yhk) (Ask-me-Anything) (archived)
A testbed to try out diffent LLMs, different fine-tuning data, etc. [LinkedIn Post](https://www.linkedin.com/posts/yogeshkulkarni_chatgpt-ai-nlp-activity-7059720029583360001-9uVm/)
