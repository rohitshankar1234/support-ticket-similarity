
import pytest

from src.agent_search_service import AgentSearchService
from src.relevance import RelevancePolicy


class FakeSemanticRetriever:

    def __init__(self):

        self.calls = 0

        self.tickets = [
            {
                "ticket_id": "T-1",
                "subject": "Duplicate payment",
                "description": "Charged twice",
                "category": "Billing",
                "resolution_notes": "Investigate payment retry"
            },
            {
                "ticket_id": "T-2",
                "subject": "Payment failure",
                "description": "Payment rejected",
                "category": "Billing",
                "resolution_notes": "Check payment processor"
            },
            {
                "ticket_id": "T-3",
                "subject": "Dashboard error",
                "description": "Blank chart",
                "category": "Dashboard",
                "resolution_notes": "Check chart data"
            }
        ]

    def score_all(self, query):

        self.calls += 1

        return {
            "T-1": 0.90,
            "T-2": 0.60,
            "T-3": 0.20
        }


@pytest.fixture
def service():

    semantic = FakeSemanticRetriever()

    return AgentSearchService(
        retrievers={"Semantic": semantic},
        semantic=semantic,
        relevance_policy=RelevancePolicy()
    )


def test_strong_match(service):

    results = service.search("Duplicate payment")

    assert results[0]["ticket_id"] == "T-1"

    assert results[0]["match_status"] == "STRONG_MATCH"

    assert results[0]["resolution"] is not None


def test_related_match(service):

    results = service.search("Duplicate payment")

    assert results[1]["match_status"] == "RELATED_MATCH"

    assert results[1]["resolution"] is not None


def test_insufficient_match(service):

    results = service.search("Duplicate payment")

    assert results[2]["match_status"] == "INSUFFICIENT_MATCH"

    assert results[2]["resolution"] is None


def test_empty_query(service):

    assert service.search("") == []

    assert service.semantic.calls == 0


def test_top_k(service):

    results = service.search(
        "Duplicate payment",
        top_k=1
    )

    assert len(results) == 1


def test_unsupported_algorithm(service):

    with pytest.raises(ValueError):

        service.search(
            "Duplicate payment",
            algorithm="Unknown"
        )


def test_semantic_inference_called_once(service):

    service.search("Duplicate payment")

    assert service.semantic.calls == 1
