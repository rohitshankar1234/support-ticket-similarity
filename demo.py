from pathlib import Path

from src.ticket_utils import load_tickets
from src.retrievers.bm25 import BM25Retriever
from src.retrievers.semantic import SemanticRetriever
from src.retrievers.hybrid import HybridRetriever
from src.relevance import RelevancePolicy
from src.search_service import TicketSearchService


BASE_DIR = Path(__file__).resolve().parent


def main():

    historical = load_tickets(
        BASE_DIR / "data" / "tickets.json"
    )

    incoming = load_tickets(
        BASE_DIR / "data" / "new_tickets.json"
    )

    bm25 = BM25Retriever(historical)
    semantic = SemanticRetriever(historical)

    hybrid = HybridRetriever([bm25, semantic])

    policy = RelevancePolicy(
        strong_threshold=0.80,
        related_threshold=0.60
    )

    service = TicketSearchService(
        bm25,
        semantic,
        hybrid,
        policy
    )

    for ticket in incoming:

        query = (
            ticket["subject"] + " " +
            ticket["description"]
        )

        print("\n" + "=" * 70)
        print(ticket["ticket_id"], ticket["subject"])
        print("=" * 70)

        results = service.search(query, top_k=3)

        if not any(
            result["match_status"] == "STRONG_MATCH"
            for result in results
        ):
            print(
                "No sufficiently strong historical "
                "resolution found. Manual investigation required."
            )

        for result in results:

            print("\nMatched ticket:", result["ticket_id"])
            print("Subject:", result["subject"])

            print(
                f"RRF score: {result['rrf_score']:.4f}"
            )

            print(
                f"Semantic score: "
                f"{result['semantic_score']:.4f}"
            )

            print("Status:", result["match_status"])

            if result["resolution"]:
                print("Resolution:", result["resolution"])
            else:
                print("Resolution: Withheld by relevance policy")


if __name__ == "__main__":
    main()