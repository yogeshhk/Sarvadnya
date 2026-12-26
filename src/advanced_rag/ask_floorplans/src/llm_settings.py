"""Language model settings for this bot (plus the small helpers its JSON prompts need).

One setting picks the provider: LLM_PROVIDER, "lmstudio" (local, default) or "groq".
Change the default here, or set it in the environment or a .env file.
"""
import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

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


# LM Studio accepts only "json_schema" or "text" here, so JSON mode is asked for on Groq alone.
JSON_ARGS = {"response_format": {"type": "json_object"}} if LLM_PROVIDER == "groq" else {}


def make_client(api_key=None):
    """OpenAI-compatible client for the chosen provider."""
    if not api_key and missing_key():
        raise ValueError("GROQ_API_KEY is not set")
    return OpenAI(base_url=LLM_BASE_URL, api_key=api_key or LLM_API_KEY)


def parse_json(text: str) -> dict:
    """Read the JSON object in a model reply, with or without surrounding text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group())
