"""Offline tests of the engine that needs no Rasa server, on the bundled table."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dfengine_local import LocalDfEngine


@pytest.fixture(scope="module")
def engine():
    return LocalDfEngine(str(HERE / "data" / "countries.csv"), "Country")


def cell(engine, country, column):
    return str(engine.df.loc[engine.df["Country"] == country, column].values[0]).replace(";", ",")


@pytest.mark.parametrize("question, country, column", [
    ("What is the population of China?", "China", "Population"),
    ("tell me the background of algeria", "Algeria", "Background"),
    ("What is the population growth rate of India?", "India", "Population growth rate"),
    ("Climate of Antigua and Barbuda", "Antigua and Barbuda", "Climate"),
])
def test_answer_is_the_cell_of_the_table(engine, country, column, question):
    assert engine.query(question) == cell(engine, country, column)


def test_missing_part_is_asked_for(engine):
    assert "specify both" in engine.query("Tell me about China")


def test_greeting_and_nonsense(engine):
    assert engine.query("Hi") in engine.std_responses["greet"]
    assert "didn't understand" in engine.query("qwerty zxcvb")
