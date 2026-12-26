# Sarvadnya (सर्वज्ञ), an All-Knowing Chatbot!!

[![License: MIT](https://img.shields.io/github/license/yogeshhk/Sarvadnya)](./LICENSE)
[![Last Commit](https://img.shields.io/github/last-commit/yogeshhk/Sarvadnya)](https://github.com/yogeshhk/Sarvadnya/commits/master)
[![Issues](https://img.shields.io/github/issues/yogeshhk/Sarvadnya)](https://github.com/yogeshhk/Sarvadnya/issues)
[![Stars](https://img.shields.io/github/stars/yogeshhk/Sarvadnya?style=social)](https://github.com/yogeshhk/Sarvadnya/stargazers)

**Sarvadnya is a chatbot repository:** NLP and LLM chatbots on custom data, using retrieval (RAG) and fine-tuning,
grouped by approach in [`src/`](./src/README.md). It packs up this generation of chatbot work as a finished collection:
some bots are repaired and kept, the others stay archived for reference.

> **Parked (December 2026).** No new work for now; it restarts on internship interest (open an issue if you have it).
> Not run so far: the graph mode of `ask_biomedical` (needs a Neo4j server); video rendering in `ask_manim`; GraphRAG
> answering and the benchmark in `ask_yogasutra`; the fine-tuning scripts and their pages, and the embedding-model
> retrieval, in `ask_manahprarupe`; the Streamlit page of `ask_almanack`; the document parser of `ask_finance` (its
> page was checked with a stand-in answer only); the Chainlit pages of `ask_bharat`, `ask_gandharva` and
> `ask_medicine` (they do not import on the current pins); the Rasa mode of `ask_dataframe`; the older scripts on 2023
> APIs; and a fresh install of the rewritten `requirements.txt` files. No archived bot has been run on LM Studio
> itself. Details are in [TODO.md](./TODO.md) and each bot's README.

![Ask GST demo — asking "Who decides the rates?" and getting "1st July 2017"](./assets/screenshot_ask_gst.jpg)

Chatbots can be real WoW!! The recent evidence is: ChatGPT. Now that they are more human-like with the latest LLMs (Large Language Models). But these LLMs are Pretrained on their own (HUGE) data. Mere mortals don't have any ways ($$, time, expertise) to train own LLMs. RAG and/or Fine-tuning is the way out for Domain Adaptation ie. LLMs answering on your corpus. This repo is a collection of various [PoCs (Proof-of-Concepts)](./src/README.md) to interface custom data using LLMs.


# What?

## PoCs Projects
- Prep chatbots of various modalities, use cases and domains, diff datasets
- Prep videos, write Medium Posts (GDE/TH), LinkedIn posts, Youtube channel 

# Modes
- Retrieval Augmented Generation (RAG) on own data
- Fine-tuning LLMs with own data using LoRA etc

## RAG
- When?: {less, streaming, private} data and less {compute, money, expertise}
- What?:
	- on knowledge graphs, more grounding
	- tabular financial data, representation and similarity
	- midcurveNN Geometric serialization and retrieval
	- active loop idea of fine-tuning your data
	- Langchain and Llamaindex with any new LLM


## Fine-Tuning
- When? Sufficient curated date is available, not a whole lot though, in a batch (not running) state
- What: Instead of unstructured text (input prompts) to unstructured text (output response), more value is in prompt to structured output, such as :
	- text2json: many enterprises such as financial companies.
	- text2cypher: for graph databases, from Neo4j, like Langchain implementation by Tomaz Britanic
	- text2SQL: classical case, many pro solutions available, study them, follow them, for other QLs
	- text2Manim: Maths Animation, dataset available, see if generated video can be shown in the same streamlit page
	- text23DJS: Good for 3D+LLM+Agents like Metamorph from Nvidia, Geometry or shape representation as text, is the key
	- textGraph2textGraph: MidcurveNN if we get Graph representation as text, right.
	
- Here, key would be robust post-processing and evaluation as the response needs to be near perfect, no scope of relaxation even in syntax or format.

## Tech Stacks
- Enterprise: Google Doc AI, Vertex AI, Microsoft Azure Language AI Services
- Open Source: Langchain (Serve/Smith/Graph), HuggingFace, Streamlit for UI


## Bottom-line
- `Not looking for Success, but Wonder!!`
- तमसो मा ज्योतिर्गमय : From Dark (hidden in text data) to Light (insights)


## Folks to Follow
- Abhinav Kimothi, RAG Expert: [LinkedIn](https://www.linkedin.com/in/abhinav-kimothi/?originalSubdomain=in), [Projects Portfolio](https://www.datascienceportfol.io/abhinavkimothi), [Website](https://linktr.ee/abhinavkimothi),  [Medium](https://medium.com/@abhinavkimothi), [LinkedIn Articles](https://www.linkedin.com/in/abhinav-kimothi/recent-activity/articles/), [LinekdIn Posts](https://www.linkedin.com/in/abhinav-kimothi/recent-activity/all/), [Company](https://www.yarnit.app/)
- Pradip Nichite, Freelancing Expert: [LinkedIn](https://www.linkedin.com/in/pradipnichite/), [Projects Portfolio](https://www.aidemos.com/), [Blog](https://pradipnichite.hashnode.dev/), [Youtube](https://www.youtube.com/channel/UC3-uyUX8s536lUkrWwYvfDg), [LinekdIn Posts](https://www.linkedin.com/in/pradipnichite/recent-activity/all/), [Company](https://www.futuresmart.ai/)
- Sahar Mor: [LinkedIn](https://www.linkedin.com/in/sahar-mor/), [Blogs](https://www.aitidbits.ai/)

## Publications so far
- [SaaS LLM](https://medium.com/google-developer-experts/saasgpt-84ba80265d0f)
- [AskAlmanackBot](https://www.linkedin.com/feed/update/urn:li:ugcPost:7049347127029698560/)
- [GST FAQs Bot](https://medium.com/google-cloud/building-a-gst-faqs-app-d8d903eb9c6)

## References
- [LangChain How to and guides](https://www.youtube.com/playlist?list=PL8motc6AQftk1Bs42EW45kwYbyJ4jOdiZ)
- [Building the Future with LLMs, LangChain, & Pinecone](https://www.youtube.com/watch?v=nMniwlGyX-c)
- [LangChain for Gen AI and LLMs - James Briggs](https://www.youtube.com/playlist?list=PLIUOU7oqGTLieV9uTIFMm6_4PXg-hlN6F)
- [Finetuning GPT-3 David Shapiro ~ AI](https://www.youtube.com/playlist?list=PLV3Fr1UUO9bFg3tKw_-6djIhgId1z74JU)
- [Build overpowered AI apps with the OP stack (OpenAI + Pinecone)](https://www.youtube.com/watch?v=-dZrNj2mVHo)
- [Learn about AI Language Models and Reinforcement Learning Kamalraj M M](https://www.youtube.com/playlist?list=PLbzjzOKeYPCpp3NCeQioevM0YpZa5VqcS)
- [GPT-4 & LangChain Tutorial: How to Chat With A 56-Page PDF Document (w/Pinecone)](https://www.youtube.com/watch?v=ih9PBGVVOO4)
- [LangChain - Data Independent](https://www.youtube.com/playlist?list=PLqZXAkvF1bPNQER9mLmDbntNfSpzdDIU5)
- [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997v1)


## Disclaimer:
The author ([open an issue](https://github.com/yogeshhk/Sarvadnya/issues) to get in touch) gives no guarantee of the results of the program. It is just a fun script. Lot of improvements are still to be made. So, don’t depend on it at all.
