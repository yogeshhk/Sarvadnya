import os
import logging
import nltk
import pandas as pd
import numpy as np
from nltk.stem.lancaster import LancasterStemmer

logger = logging.getLogger(__name__)

from vectorizers.factory import get_vectoriser

import faiss

class FaqEngine:
    def __init__(self, faqslist, type='tfidf'):
        self.faqslist = faqslist
        self.vector_store = None
        self.stemmer = LancasterStemmer()
        self.build_model(type)

    def cleanup(self, sentence):
        word_tok = nltk.word_tokenize(sentence)
        stemmed_words = [self.stemmer.stem(w) for w in word_tok]
        return ' '.join(stemmed_words)

    def build_model(self, type):
        self.vectorizer = get_vectoriser(type)
        dataframeslist = [pd.read_csv(csvfile).dropna() for csvfile in self.faqslist]
        self.data = pd.concat(dataframeslist, ignore_index=True)
        self.data['Clean_Question'] = self.data['Question'].apply(self.cleanup)

        embeddings = self.vectorizer.vectorize(self.data['Clean_Question'].tolist())
        embeddings = np.array(embeddings).astype('float32')  # FAISS requires float32
        self.data['Question_embeddings'] = list(embeddings)
        self.questions = self.data['Question'].values

        # FAISS index on cosine similarity. With L2 distance a question made only of stop words
        # (a zero vector, as some greetings are) beat every partial match.
        d = embeddings.shape[1]
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(d)
        if index.is_trained:
            index.add(embeddings)
        self.vector_store = index

    def query(self, usr):
        try:
            cleaned_usr = self.cleanup(usr)
            t_usr_array = self.vectorizer.query(cleaned_usr).astype('float32')  # Ensure float32

            faiss.normalize_L2(t_usr_array)
            top_k = 1
            D, I = self.vector_store.search(t_usr_array, top_k)
            question_index = int(I[0][0])
            return self.data['Answer'][question_index]

        except Exception as e:
            logger.exception("Query failed for input: %r", usr)
            return f"Could not follow your question [{usr}], Try again."


if __name__ == "__main__":
    base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    faqslist = [
        os.path.join(base_path, "Greetings.csv"),
        os.path.join(base_path, "GST FAQs 2.csv")
    ]
    faqmodel = FaqEngine(faqslist, 'sentence-transformer')  # or your chosen tag
    response = faqmodel.query("Hi")
    print(response)
