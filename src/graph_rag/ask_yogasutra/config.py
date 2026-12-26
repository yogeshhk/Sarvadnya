"""
Shared configuration constants for all ask_yogasutra backends.

Import from here instead of defining these in each backend file so that
a model change only needs to be made in one place.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Embedding model — lightweight 384-dim model, good balance of speed and quality.
# Must match the model used when indices were originally built; changing this
# requires clearing models/ and rebuilding all persisted indices.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Language model. One setting picks the provider: LLM_PROVIDER, "lmstudio" (local, default) or "groq".
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "lmstudio").strip().lower()

PROVIDERS = {
    "lmstudio": {
        "base_url": os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
        "api_key": "lm-studio",  # any text; LM Studio does not check it by default
        "model": os.getenv("LMSTUDIO_MODEL", "openai/gpt-oss-20b"),
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key": os.getenv("GROQ_API_KEY", ""),
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    },
}

if LLM_PROVIDER not in PROVIDERS:
    raise ValueError(f"LLM_PROVIDER must be 'lmstudio' or 'groq', not '{LLM_PROVIDER}'")

LLM_BASE_URL = PROVIDERS[LLM_PROVIDER]["base_url"]
LLM_API_KEY = PROVIDERS[LLM_PROVIDER]["api_key"]
LLM_MODEL_NAME = PROVIDERS[LLM_PROVIDER]["model"]

# Base directory for persisted LlamaIndex indices (relative to the project root)
PERSIST_BASE_DIR = "models"

DATA_DIR = Path(__file__).resolve().parent / "data"


def bundled_graph_path() -> Path:
    """The full graph (data/graph.json) when present, else the small public sample."""
    full = DATA_DIR / "graph.json"
    return full if full.exists() else DATA_DIR / "graph_small.json"
