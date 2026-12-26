"""Offline tests of the TF-IDF engine; needs only the NLTK tokenizer data."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import faqengine
from vectorizers.tfidfvectorgenerator import TfidfVectorGenerator


@pytest.fixture
def engine(tmp_path, monkeypatch):
    # keep the fitted vectoriser out of the project folder
    monkeypatch.setattr(faqengine, "get_vectoriser", lambda name: TfidfVectorGenerator(str(tmp_path)))
    faqs = tmp_path / "faqs.csv"
    pd.DataFrame({
        "Question": ["How do I block a lost card?", "What is the home loan interest rate?"],
        "Answer": ["Call the helpline.", "See the rate sheet."],
    }).to_csv(faqs, index=False)
    return faqengine.FaqEngine([str(faqs)], "tfidf")


def test_closest_question_gives_its_answer(engine):
    assert engine.query("I lost my card") == "Call the helpline."
    assert engine.query("loan interest") == "See the rate sheet."


def test_unknown_vectoriser_is_refused():
    from vectorizers.factory import get_vectoriser
    with pytest.raises(ValueError):
        get_vectoriser("nonsense")
