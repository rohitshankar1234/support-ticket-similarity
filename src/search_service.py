

class TicketSearchService:

    def __init__(
        self,
        bm25,
        semantic,
        hybrid,
        relevance_policy
    ):

        self.bm25 = bm25
        self.semantic = semantic
        self.hybrid = hybrid
        self.relevance_policy = relevance_policy

    def search(self, query, top_k=3):

        if not query.strip() or top_k <= 0:
            return []

        candidate_k = max(
            self.hybrid.candidate_k,
            top_k
        )

        # 1. Lexical retrieval
        lexical_results = self.bm25.search(
            query,
            top_k=candidate_k
        )

        # 2. Semantic inference - once per request
        semantic_scores = self.semantic.score_all(query)

        ranked_semantic = sorted(
            self.semantic.tickets,
            key=lambda ticket: semantic_scores.get(
                ticket["ticket_id"], 0.0
            ),
            reverse=True
        )

        semantic_results = [
            (ticket, semantic_scores[ticket["ticket_id"]])
            for ticket in ranked_semantic[:candidate_k]
            if semantic_scores.get(
                ticket["ticket_id"], 0.0
            ) > 0
        ]

        # 3. Combine rankings
        hybrid_results = self.hybrid.fuse(
            [lexical_results, semantic_results],
            top_k=top_k
        )

        # 4. Apply relevance policy
        results = []

        for ticket, rrf_score in hybrid_results:

            semantic_score = semantic_scores.get(
                ticket["ticket_id"], 0.0
            )

            status = self.relevance_policy.assess(
                semantic_score
            )

            results.append({
                "ticket_id": ticket["ticket_id"],
                "subject": ticket["subject"],
                "category": ticket["category"],
                "rrf_score": rrf_score,
                "semantic_score": semantic_score,
                "match_status": status,
                "resolution": (
                    ticket["resolution_notes"]
                    if status == "STRONG_MATCH"
                    else None
                )
            })

        return results