
from sentence_transformers import SentenceTransformer


class SemanticRetriever:

    def __init__(
        self,
        tickets,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):

        self.tickets = list(tickets)

        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )

        corpus = [
            ticket["subject"] + " " + ticket["description"]
            for ticket in self.tickets
        ]

        self.document_embeddings = (
            self.model.encode(
                corpus,
                batch_size=32,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )
            if corpus else None
        )

    def score_all(self, query):

        if not query.strip():
            return {}

        if self.document_embeddings is None:
            return {}

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        scores = (
            self.document_embeddings @ query_embedding.T
        ).flatten()

        return {
            ticket["ticket_id"]: float(score)
            for ticket, score in zip(self.tickets, scores)
        }

    def search(self, query, top_k=3):

        if top_k <= 0:
            return []

        scores = self.score_all(query)

        ranked = sorted(
            self.tickets,
            key=lambda ticket: scores.get(
                ticket["ticket_id"], 0.0
            ),
            reverse=True
        )

        return [
            (ticket, scores[ticket["ticket_id"]])
            for ticket in ranked[:top_k]
            if scores.get(ticket["ticket_id"], 0.0) > 0
        ]
