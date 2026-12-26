"""
Factory function to return the appropriate Vectoriser class.

Each vectoriser is imported only when chosen, so that TF-IDF needs no other library and works offline.
"""

import os


def get_vectoriser(model_name, model_dir_path=None):
    if model_dir_path is None:
        model_dir_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

    model_name = model_name.lower()

    if model_name == "tfidf":
        from vectorizers.tfidfvectorgenerator import TfidfVectorGenerator
        return TfidfVectorGenerator(model_dir_path)
    elif model_name == "spacy":
        from vectorizers.spacysent2vecgenerator import SpacySent2VecGenerator
        return SpacySent2VecGenerator(model_dir_path)
    elif model_name in ("bert", "sentence-transformer"):
        from vectorizers.bertgenerator import BertGenerator
        return BertGenerator()
    elif model_name == "openai":
        from vectorizers.openaigenerator import OpenAIGenerator
        return OpenAIGenerator(model_dir_path)
    else:
        raise ValueError(f"Unsupported model type: {model_name}")
