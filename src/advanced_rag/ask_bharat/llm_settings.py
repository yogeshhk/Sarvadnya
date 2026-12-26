"""Language model settings for this bot.

One setting picks the provider: LLM_PROVIDER, "lmstudio" (local, default) or "groq".
Change the default here, or set it in the environment or a .env file.
"""
import os

from dotenv import load_dotenv

load_dotenv()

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
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    },
}

if LLM_PROVIDER not in PROVIDERS:
    raise ValueError(f"LLM_PROVIDER must be 'lmstudio' or 'groq', not '{LLM_PROVIDER}'")

LLM_BASE_URL = PROVIDERS[LLM_PROVIDER]["base_url"]
LLM_API_KEY = PROVIDERS[LLM_PROVIDER]["api_key"]
LLM_MODEL = PROVIDERS[LLM_PROVIDER]["model"]


def missing_key() -> bool:
    """True when Groq is chosen but GROQ_API_KEY is not set."""
    return LLM_PROVIDER == "groq" and not LLM_API_KEY
