from pathlib import Path
from collections import Counter

from src.ticket_utils import (
    load_tickets, 
    find_top_matches
    )

BASE_DIR = Path(__file__).resolve().parent

HISTORICAL_PATH = BASE_DIR / "data" / "tickets.json"
INCOMING_PATH = BASE_DIR / "data" / "new_tickets.json"


def main():

    # 1. Load datasets
    historical_tickets = load_tickets(HISTORICAL_PATH)
    incoming_tickets = load_tickets(INCOMING_PATH)

    # 2. Analyze dataset
    print("=" * 70)
    print("DATASET ANALYSIS")
    print("=" * 70)

    print("Historical tickets:", len(historical_tickets))
    print("Incoming tickets:", len(incoming_tickets))

    categories = Counter(
        ticket["category"]
        for ticket in historical_tickets
    )

    print("\nCategory distribution:")

    for category, count in categories.items():
        print(f"{category}: {count}")

    # 3. Process each incoming ticket
    for incoming in incoming_tickets:

        print("\n" + "=" * 70)
        print("Incoming ticket:", incoming["ticket_id"])
        print("Subject:", incoming["subject"])
        print("Description:", incoming["description"])
        print("=" * 70)

        query = (
            incoming["subject"] + " " +
            incoming["description"]
        )

        # 4. Retrieve similar historical tickets
        matches = find_top_matches(
            query,
            historical_tickets,
            top_n=3
        )

        # 5. Display ranked results
        for rank, (ticket, score) in enumerate(
            matches, start=1
        ):
            print(f"\nRank: {rank}")
            print("Ticket ID:", ticket["ticket_id"])
            print("Subject:", ticket["subject"])
            print("Category:", ticket["category"])
            print(f"Similarity score: {score:.4f}")
            print("Resolution:", ticket["resolution_notes"])


if __name__ == "__main__":
    main()