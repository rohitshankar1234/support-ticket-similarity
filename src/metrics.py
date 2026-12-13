def hit_at_k(retrieved_ids, relevant_ids, k=3):

    relevant = set(relevant_ids)

    return int(
        any(
            ticket_id in relevant
            for ticket_id in retrieved_ids[:k]
        )
    )


def reciprocal_rank(retrieved_ids, relevant_ids, k=3):

    relevant = set(relevant_ids)

    for rank, ticket_id in enumerate(
        retrieved_ids[:k], start=1
    ):

        if ticket_id in relevant:
            return 1.0 / rank

    return 0.0


def precision_at_k(retrieved_ids, relevant_ids, k=3):

    if k <= 0:
        return 0.0

    relevant = set(relevant_ids)

    matches = len(
        set(retrieved_ids[:k]) & relevant
    )

    return matches / k