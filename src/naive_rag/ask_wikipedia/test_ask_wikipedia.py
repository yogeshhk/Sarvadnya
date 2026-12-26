"""Runs main_driver.py with fake Wikipedia, store and model: offline, nothing downloaded or written."""
import runpy
import sys
import types
from pathlib import Path

import langchain_community.document_loaders
import langchain_huggingface
import langchain_openai
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

HERE = Path(__file__).resolve().parent


class FakeStore:
    def __init__(self, **kwargs):
        self.docs = []

    def get(self, limit):
        return {"ids": self.docs[:limit]}

    def add_documents(self, docs):
        self.docs += docs

    def as_retriever(self, **kwargs):
        return types.SimpleNamespace(invoke=lambda question: self.docs[:2])


class FakeLoader:
    def __init__(self, query, load_max_docs):
        self.query = query

    def load(self):
        return [Document(page_content=f"About {self.query}.", metadata={"source": f"wiki/{self.query}"})]


def test_answers_with_sources(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(HERE))
    monkeypatch.delitem(sys.modules, "llm_settings", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "lmstudio")
    monkeypatch.setitem(sys.modules, "langchain_chroma", types.SimpleNamespace(Chroma=FakeStore))
    monkeypatch.setattr(langchain_community.document_loaders, "WikipediaLoader", FakeLoader)
    monkeypatch.setattr(langchain_huggingface, "HuggingFaceEmbeddings", lambda **kwargs: None)
    monkeypatch.setattr(langchain_openai, "ChatOpenAI", lambda **kwargs: types.SimpleNamespace(
        invoke=lambda messages: AIMessage(content="A fixed answer.")))
    import wikipedia
    monkeypatch.setattr(wikipedia.wikipedia, "requests", wikipedia.wikipedia.requests)  # restored afterwards

    runpy.run_path(str(HERE / "main_driver.py"))

    out = capsys.readouterr().out
    assert "A fixed answer." in out
    assert "wiki/Machine Learning" in out
