
import pytest

from src.retrievers.tfidf import TfidfRetriever
from src.retrievers.bm25 import BM25Retriever
from src.retrievers.hybrid import HybridRetriever


@pytest.fixture
def tickets():

    return [
        {
            "ticket_id": "T-1",
            "subject": "Password reset failure",
            "description": "Password authentication rejected"
        },
        {
            "ticket_id": "T-2",
            "subject": "Duplicate payment",
            "description": "Customer charged twice"
        },
        {
            "ticket_id": "T-3",
            "subject": "Blank dashboard",
            "description": "Revenue chart contains no data"
        }
    ]


@pytest.mark.parametrize(
    "retriever_class",
    [TfidfRetriever, BM25Retriever]
)
def test_relevant_ticket_ranked_first(
    tickets,
    retriever_class
):

    retriever = retriever_class(tickets)

    results = retriever.search(
        "duplicate payment charged twice"
    )

    assert len(results) > 0

    assert results[0][0]["ticket_id"] == "T-2"


@pytest.mark.parametrize(
    "retriever_class",
    [TfidfRetriever, BM25Retriever]
)
def test_empty_query(tickets, retriever_class):

    retriever = retriever_class(tickets)

    assert retriever.search("") == []


@pytest.mark.parametrize(
    "retriever_class",
    [TfidfRetriever, BM25Retriever]
)
def test_unknown_terms(tickets, retriever_class):

    retriever = retriever_class(tickets)

    assert retriever.search("xyzabc123") == []


@pytest.mark.parametrize(
    "retriever_class",
    [TfidfRetriever, BM25Retriever]
)
def test_invalid_top_k(tickets, retriever_class):

    retriever = retriever_class(tickets)

    assert retriever.search("password", top_k=0) == []


def test_hybrid_rank_fusion(tickets):

    hybrid = HybridRetriever(
        retrievers=[],
        rrf_k=60
    )

    rankings = [
        [
            (tickets[0], 10.0),
            (tickets[1], 8.0)
        ],
        [
            (tickets[1], 0.90),
            (tickets[2], 0.70)
        ]
    ]

    results = hybrid.fuse(
        rankings,
        top_k=3
    )

    assert results[0][0]["ticket_id"] == "T-2"

    expected_score = 1 / 62 + 1 / 61

    assert results[0][1] == pytest.approx(
        expected_score
    )
