
import json

from pathlib import Path

from src.ticket_utils import load_tickets
from src.retrievers.semantic import SemanticRetriever


BASE_DIR = Path(__file__).resolve().parent

TOP_K = 3

THRESHOLDS = [
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85
]


def evaluate_threshold(cached_results, threshold):

    tp = 0
    fp = 0
    fn = 0

    correct_decisions = 0
    presented_queries = 0

    for item in cached_results:

        expected = set(item["resolution_ids"])

        presented = {
            ticket_id
            for ticket_id, score in item["matches"]
            if score >= threshold
        }

        tp += len(presented & expected)
        fp += len(presented - expected)
        fn += len(expected - presented)

        if presented:
            presented_queries += 1

        if presented == expected:
            correct_decisions += 1

    precision = (
        tp / (tp + fp)
        if tp + fp else None
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else None
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else None
    )

    return {
        "threshold": threshold,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "coverage": (
            presented_queries / len(cached_results)
        ),
        "decision_accuracy": (
            correct_decisions / len(cached_results)
        )
    }


def main():

    historical = load_tickets(
        BASE_DIR / "data" / "tickets.json"
    )

    incoming = load_tickets(
        BASE_DIR / "evaluation" /
        "challenge_tickets.json"
    )

    with open(
        BASE_DIR / "evaluation" /
        "challenge_ground_truth.json",
        encoding="utf-8"
    ) as f:

        labels = json.load(f)

    semantic = SemanticRetriever(historical)

    cached_results = []

    print("\nCANDIDATE SIMILARITY SCORES")

    for ticket in incoming:

        query = (
            ticket["subject"] + " " +
            ticket["description"]
        )

        results = semantic.search(
            query,
            top_k=TOP_K
        )

        matches = [
            (match["ticket_id"], score)
            for match, score in results
        ]

        expected = labels[ticket["ticket_id"]]

        cached_results.append({
            "query_id": ticket["ticket_id"],
            "resolution_ids": expected["resolution_ids"],
            "matches": matches
        })

        print("\n", ticket["ticket_id"])
        print("Expected:", expected["resolution_ids"])

        for ticket_id, score in matches:

            print(f"{ticket_id}: {score:.4f}")

    report = [
        evaluate_threshold(
            cached_results,
            threshold
        )
        for threshold in THRESHOLDS
    ]

    print("\nTHRESHOLD ANALYSIS")
    print(json.dumps(report, indent=4))

    output = {
        "algorithm": "Semantic",
        "query_count": len(incoming),
        "candidate_scores": cached_results,
        "threshold_metrics": report
    }

    output_path = (
        BASE_DIR / "evaluation" /
        "calibration_results.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(output, f, indent=4)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
