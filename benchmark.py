
import json
import argparse

from pathlib import Path
from time import perf_counter
from statistics import mean

import numpy as np

from src.ticket_utils import load_tickets
from src.retrievers.tfidf import TfidfRetriever
from src.retrievers.bm25 import BM25Retriever
from src.retrievers.semantic import SemanticRetriever
from src.retrievers.hybrid import HybridRetriever

from src.metrics import (
    hit_at_k,
    reciprocal_rank,
    precision_at_k
)

from src.relevance import RelevancePolicy
from src.search_service import TicketSearchService


BASE_DIR = Path(__file__).resolve().parent

TOP_K = 3
REPEATS = 20


def benchmark_retriever(
    name,
    retriever,
    incoming,
    ground_truth
):

    hits_1 = []
    hits_3 = []
    reciprocal_ranks = []
    precisions = []
    latencies = []

    for ticket in incoming:

        query = (
            ticket["subject"] + " " +
            ticket["description"]
        )

        expected = ground_truth[ticket["ticket_id"]]
        relevant_ids = expected["relevant_ids"]

        # Warm-up request
        results = retriever.search(query, top_k=TOP_K)

        retrieved_ids = [
            match["ticket_id"]
            for match, _ in results
        ]

        # Measure repeated search latency
        for _ in range(REPEATS):

            start = perf_counter()

            retriever.search(query, top_k=TOP_K)

            latencies.append(
                (perf_counter() - start) * 1000
            )

        # Evaluate ranking only for answerable queries
        if not relevant_ids:
            continue

        hits_1.append(
            hit_at_k(retrieved_ids, relevant_ids, 1)
        )

        hits_3.append(
            hit_at_k(retrieved_ids, relevant_ids, 3)
        )

        reciprocal_ranks.append(
            reciprocal_rank(
                retrieved_ids, relevant_ids, 3
            )
        )

        precisions.append(
            precision_at_k(
                retrieved_ids, relevant_ids, 3
            )
        )

    return {
        "algorithm": name,
        "evaluated_queries": len(hits_1),
        "hit_at_1": mean(hits_1),
        "hit_at_3": mean(hits_3),
        "mrr_at_3": mean(reciprocal_ranks),
        "precision_at_3": mean(precisions),
        "mean_latency_ms": mean(latencies),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        )
    }


def evaluate_policy(service, incoming, ground_truth):

    correct_presentations = 0
    incorrect_presentations = 0
    correct_abstentions = 0
    incorrect_abstentions = 0

    for ticket in incoming:

        query = (
            ticket["subject"] + " " +
            ticket["description"]
        )

        expected = ground_truth[ticket["ticket_id"]]

        expected_ids = set(expected["resolution_ids"])

        results = service.search(query, top_k=TOP_K)

        presented_ids = {
            result["ticket_id"]
            for result in results
            if result["resolution"] is not None
        }

        if presented_ids:

            if (
                expected_ids
                and presented_ids.issubset(expected_ids)
            ):
                correct_presentations += 1
            else:
                incorrect_presentations += 1

        elif not expected_ids:
            correct_abstentions += 1

        else:
            incorrect_abstentions += 1

    total = len(incoming)

    presentations = (
        correct_presentations +
        incorrect_presentations
    )

    abstentions = (
        correct_abstentions +
        incorrect_abstentions
    )

    return {
        "total_queries": total,
        "correct_presentations": correct_presentations,
        "incorrect_presentations": incorrect_presentations,
        "correct_abstentions": correct_abstentions,
        "incorrect_abstentions": incorrect_abstentions,
        "coverage": presentations / total,
        "abstention_rate": abstentions / total,
        "presentation_precision": (
            correct_presentations / presentations
            if presentations else None
        ),
        "decision_accuracy": (
            correct_presentations +
            correct_abstentions
        ) / total
    }


def main():

    parser = argparse.ArgumentParser(
    description="Support ticket retrieval benchmark"
   )

    parser.add_argument(
        "--queries",
        default="data/new_tickets.json"
    )

    parser.add_argument(
        "--labels",
        default="evaluation/ground_truth.json"
    )

    parser.add_argument(
        "--output",
        default="evaluation/benchmark_results.json"
    )

    args = parser.parse_args()

    historical = load_tickets(
        BASE_DIR / "data" / "tickets.json"
    )

    incoming = load_tickets(
    BASE_DIR / args.queries
    )

    with open(
        BASE_DIR / args.labels,
        encoding="utf-8"
    ) as f:

        ground_truth = json.load(f)

        

    tfidf = TfidfRetriever(historical)
    bm25 = BM25Retriever(historical)
    semantic = SemanticRetriever(historical)

    hybrid = HybridRetriever([bm25, semantic])

    retrievers = {
        "TF-IDF": tfidf,
        "BM25": bm25,
        "Semantic": semantic,
        "Hybrid": hybrid
    }

    report = []

    for name, retriever in retrievers.items():

        metrics = benchmark_retriever(
            name,
            retriever,
            incoming,
            ground_truth
        )

        report.append(metrics)

    policy = RelevancePolicy()

    service = TicketSearchService(
        bm25,
        semantic,
        hybrid,
        policy
    )

    policy_metrics = evaluate_policy(
        service,
        incoming,
        ground_truth
    )

    output = {
        "historical_ticket_count": len(historical),
        "incoming_ticket_count": len(incoming),
        "repeats_per_query": REPEATS,
        "retrieval_metrics": report,
        "policy_metrics": policy_metrics
    }

    print(json.dumps(output, indent=4))

    

    output_path = BASE_DIR / args.output

    with open(output_path, "w", encoding="utf-8") as f:

        json.dump(output, f, indent=4)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
