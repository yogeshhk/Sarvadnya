"""Runs the Streamlit app with a fake model and fake embeddings: offline, nothing downloaded."""
import sys
from pathlib import Path

import langchain_huggingface
import langchain_openai
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListLLM
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent


def test_question_gets_the_model_answer(monkeypatch):
    monkeypatch.chdir(HERE)  # the app reads ./data
    monkeypatch.syspath_prepend(str(HERE))
    monkeypatch.delitem(sys.modules, "llm_settings", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "lmstudio")
    monkeypatch.setattr(langchain_huggingface, "HuggingFaceEmbeddings",
                        lambda **kwargs: DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(langchain_openai, "ChatOpenAI",
                        lambda **kwargs: FakeListLLM(responses=["A fixed answer."]))

    app = AppTest.from_file(str(HERE / "streamlit_main.py"), default_timeout=120).run()
    app.text_area[0].input("What is GST?")
    app.button[0].click().run()

    assert not app.exception
    assert any("A fixed answer." in block.value for block in app.markdown)
