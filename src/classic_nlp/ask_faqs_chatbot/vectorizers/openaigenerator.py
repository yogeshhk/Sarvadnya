# Embeddings from an OpenAI-compatible server: LM Studio by default.
# Groq serves no embedding models, so it is not offered here.
import os

import numpy as np
from langchain_openai import OpenAIEmbeddings

# Set these to use another server or model
BASE_URL = os.getenv("EMBEDDING_BASE_URL", "http://localhost:1234/v1")
API_KEY = os.getenv("EMBEDDING_API_KEY", "lm-studio")  # any text for LM Studio
MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")


class OpenAIGenerator:
    def __init__(self, model_dir=None):
        self.embed = OpenAIEmbeddings(
            api_key=API_KEY,
            base_url=BASE_URL,
            model=MODEL,
            check_embedding_ctx_length=False,  # send text, not OpenAI token ids
        )

    def vectorize(self, clean_questions):
        # No fallback vectors: an unreachable server must stop the engine
        return self.embed.embed_documents(clean_questions)

    def query(self, clean_usr_msg):
        return np.array([self.embed.embed_query(clean_usr_msg)])
