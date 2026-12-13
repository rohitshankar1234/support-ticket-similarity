
class AgentSearchService:

    def __init__(
        self,
        retrievers,
        semantic,
        relevance_policy
    ):

        self.retrievers = retrievers
        self.semantic = semantic
        self.relevance_policy = relevance_policy

    def search(
        self,
        query,
        algorithm="Semantic",
        top_k=3
    ):

        if not query.strip() or top_k <= 0:
            return []

        if algorithm not in self.retrievers:
            raise ValueError(
                f"Unsupported algorithm: {algorithm}"
            )

        semantic_scores = self.semantic.score_all(
            query
        )

        if algorithm == "Semantic":

            ranked = sorted(
                self.semantic.tickets,
                key=lambda ticket: semantic_scores.get(
                    ticket["ticket_id"], 0.0
                ),
                reverse=True
            )

            matches = [
                (
                    ticket,
                    semantic_scores[ticket["ticket_id"]]
                )
                for ticket in ranked[:top_k]
                if semantic_scores.get(
                    ticket["ticket_id"], 0.0
                ) > 0
            ]

        elif algorithm == "Hybrid":

            hybrid = self.retrievers["Hybrid"]

            candidate_k = max(
                hybrid.candidate_k,
                top_k
            )

            lexical_results = self.retrievers[
                "BM25"
            ].search(
                query,
                top_k=candidate_k
            )

            ranked = sorted(
                self.semantic.tickets,
                key=lambda ticket: semantic_scores.get(
                    ticket["ticket_id"], 0.0
                ),
                reverse=True
            )

            semantic_results = [
                (
                    ticket,
                    semantic_scores[ticket["ticket_id"]]
                )
                for ticket in ranked[:candidate_k]
                if semantic_scores.get(
                    ticket["ticket_id"], 0.0
                ) > 0
            ]

            matches = hybrid.fuse(
                [lexical_results, semantic_results],
                top_k=top_k
            )

        else:

            retriever = self.retrievers[algorithm]

            matches = retriever.search(
                query,
                top_k=top_k
            )

        results = []

        for rank, (ticket, score) in enumerate(
            matches, start=1
        ):

            semantic_score = semantic_scores.get(
                ticket["ticket_id"], 0.0
            )

            status = self.relevance_policy.assess(
                semantic_score
            )

            results.append({
                "rank": rank,
                "ticket_id": ticket["ticket_id"],
                "subject": ticket["subject"],
                "description": ticket["description"],
                "category": ticket["category"],
                "algorithm": algorithm,
                "ranking_score": score,
                "semantic_score": semantic_score,
                "match_status": status,
                "resolution": (
                    ticket["resolution_notes"]
                    if status in (
                        "STRONG_MATCH",
                        "RELATED_MATCH"
                    )
                    else None
                )
            })

        return results
