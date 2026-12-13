import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfRetriever:

    def __init__(self, tickets):

        self.tickets = list(tickets)

        corpus = [
            ticket["subject"] + " " + ticket["description"]
            for ticket in self.tickets
        ]

        self.vectorizer = TfidfVectorizer()

        self.document_vectors = (
            self.vectorizer.fit_transform(corpus)
            if corpus else None
        )

    def search(self, query, top_k=3):

        if not query.strip() or top_k <= 0:
            return []

        if self.document_vectors is None:
            return []

        query_vector = self.vectorizer.transform([query])

        if query_vector.nnz == 0:
            return []

        scores = cosine_similarity(
            query_vector,
            self.document_vectors
        ).flatten()

        indices = np.argsort(
            -scores, kind="stable"
        )[:top_k]

        return [
            (self.tickets[index], float(scores[index]))
            for index in indices
            if scores[index] > 0
        ]