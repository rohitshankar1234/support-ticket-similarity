from collections import defaultdict


class HybridRetriever:

    def __init__(
        self,
        retrievers,
        rrf_k=60,
        candidate_k=10
    ):

        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def search(self, query, top_k=3):

        if not query.strip() or top_k <= 0:
            return []

        rankings = [
            retriever.search(
                query,
                top_k=max(self.candidate_k, top_k)
            )
            for retriever in self.retrievers
        ]

        return self.fuse(rankings, top_k)

    def fuse(self, rankings, top_k=3):

        if top_k <= 0:
            return []

        fused_scores = defaultdict(float)
        ticket_lookup = {}

        for results in rankings:

            for rank, (ticket, _) in enumerate(
                results, start=1
            ):

                ticket_id = ticket["ticket_id"]

                ticket_lookup[ticket_id] = ticket

                fused_scores[ticket_id] += (
                    1.0 / (self.rrf_k + rank)
                )

        ranked = sorted(
            fused_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            (ticket_lookup[ticket_id], score)
            for ticket_id, score in ranked[:top_k]
        ]