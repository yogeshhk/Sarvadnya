"""DfEngine without the Rasa server: names in the question are matched against the table itself.

Usage (from this folder): python dfengine_local.py ["What is the population of China?"]
"""
import re
import sys

from dfengine import DfEngine

GREETINGS = {
    "greet": {"hi", "hey", "hello", "howdy", "good morning", "good evening"},
    "goodbye": {"bye", "goodbye", "good bye", "bye bye", "see you"},
    "affirm": {"yes", "yep", "yeah", "ok", "great", "correct"},
}


def longest_name_in(text, names):
    """The longest of the names that appears in the text as whole words, or None."""
    for name in sorted((str(n) for n in names), key=len, reverse=True):
        if name.strip() and re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", text):
            return name
    return None


class LocalDfEngine(DfEngine):
    def query_rasa(self, message):
        """Same reply shape as the Rasa server gives, worked out by name matching."""
        text = message.lower()
        plain = text.strip(" .!?")
        for intent, words in GREETINGS.items():
            if plain in words:
                return {"intent": {"name": intent}, "entities": []}
        row = longest_name_in(text, self.primary_key_values_list)
        if row:
            text = text.replace(row.lower(), " ")
        columns = [c for c in self.df.columns if c != self.primarycolumnname and not c.startswith("Unnamed")]
        col = longest_name_in(text, columns)
        entities = [{"entity": kind, "value": value} for kind, value in (("row", row), ("column", col)) if value]
        return {"intent": {"name": "query" if entities else "none"}, "entities": entities}


if __name__ == "__main__":
    engine = LocalDfEngine("data/countries.csv", "Country")
    questions = sys.argv[1:] or ["Hi", "What is the population of China?", "Tell me the background of Algeria",
                                 "What is the population growth rate of India?", "Bye"]
    for question in questions:
        print(f"Q: {question}\nA: {engine.query(question)[:300]}\n")
