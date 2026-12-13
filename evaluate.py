from pathlib import Path
from time import perf_counter

from src.ticket_utils import load_tickets
from src.retrievers.tfidf import TfidfRetriever
from src.retrievers.bm25 import BM25Retriever
from src.retrievers.semantic import SemanticRetriever
from src.retrievers.hybrid import HybridRetriever

BASE_DIR = Path(__file__).resolve().parent


def main():

    historical = load_tickets(
        BASE_DIR / "data" / "tickets.json"
    )

    incoming = load_tickets(
        BASE_DIR / "data" / "new_tickets.json"
    )

    tfidf = TfidfRetriever(historical)

    bm25 = BM25Retriever(historical)

    semantic = SemanticRetriever(historical)

    hybrid = HybridRetriever(
        retrievers=[bm25, semantic],
        rrf_k=60,
        candidate_k=10
    )

    retrievers = {
        "TF-IDF": tfidf,
        "BM25": bm25,
        "Semantic": semantic,
        "Hybrid": hybrid
    }
    

    

    for ticket in incoming:

        query = ticket["subject"] + " " + ticket["description"]

        print("\n" + "=" * 70)
        print(ticket["ticket_id"], ticket["subject"])
        print("=" * 70)

        for name, retriever in retrievers.items():

            start = perf_counter()

            results = retriever.search(query, top_k=3)

            elapsed = (perf_counter() - start) * 1000

            print(f"\nAlgorithm: {name}")
            print(f"Search latency: {elapsed:.3f} ms")

            for rank, (match, score) in enumerate(
                results, start=1
            ):

                print(
                    f"{rank}. {match['ticket_id']} | "
                    f"{score:.4f} | "
                    f"{match['subject']}"
                )


if __name__ == "__main__":
    main()