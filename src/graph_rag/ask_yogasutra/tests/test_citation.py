"""Offline: both engines add the sutra IDs of their source nodes."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.citation import CitationConversationEngine, CitationQueryEngine


def answer(*ids):
    nodes = [SimpleNamespace(metadata={"id": i}) for i in ids] + [SimpleNamespace(metadata={})]
    return SimpleNamespace(response="Yoga is stillness.", source_nodes=nodes)


def test_query_and_chat_cite_sutras():
    query = CitationQueryEngine(SimpleNamespace(query=lambda q: answer("I.3", "I.2", "I.2")))
    chat = CitationConversationEngine(SimpleNamespace(chat=lambda q, history: answer("I.2")))
    assert query.query("?").response.endswith("References: I.2, I.3")
    assert chat.query("?", []).response.endswith("References: I.2")


def test_no_empty_reference_line():
    chat = CitationConversationEngine(SimpleNamespace(chat=lambda q, history: answer()))
    assert chat.query("?", []).response == "Yoga is stillness."
