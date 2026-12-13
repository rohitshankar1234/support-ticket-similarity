import re
import numpy as np

from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, tickets):

        self.tickets = list(tickets)

        corpus = [
            self.tokenize(
                ticket["subject"] + " " + ticket["description"]
            )
            for ticket in self.tickets
        ]

        self.model = (
            BM25Okapi(corpus, k1=1.5, b=0.75)
            if corpus and any(corpus) else None
        )

    @staticmethod
    def tokenize(text):

        return re.findall(r"\b\w\w+\b", text.lower())

    def search(self, query, top_k=3):

        if not query.strip() or top_k <= 0:
            return []

        if self.model is None:
            return []

        tokens = self.tokenize(query)

        scores = self.model.get_scores(tokens)

        indices = np.argsort(
            -scores, kind="stable"
        )[:top_k]

        return [
            (self.tickets[index], float(scores[index]))
            for index in indices
            if scores[index] > 0
        ]