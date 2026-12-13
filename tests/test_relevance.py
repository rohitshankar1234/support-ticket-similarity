
import pytest

from src.relevance import RelevancePolicy


@pytest.mark.parametrize(
    "score, expected",
    [
        (1.00, "STRONG_MATCH"),
        (0.90, "STRONG_MATCH"),
        (0.80, "STRONG_MATCH"),
        (0.7999, "RELATED_MATCH"),
        (0.60, "RELATED_MATCH"),
        (0.45, "RELATED_MATCH"),
        (0.4499, "INSUFFICIENT_MATCH"),
        (0.00, "INSUFFICIENT_MATCH"),
        (-0.20, "INSUFFICIENT_MATCH")
    ]
)
def test_relevance_boundaries(score, expected):

    policy = RelevancePolicy()

    assert policy.assess(score) == expected


@pytest.mark.parametrize(
    "strong, related",
    [
        (0.40, 0.60),
        (0.50, 0.50),
        (1.20, 0.45),
        (0.80, -0.10)
    ]
)
def test_invalid_thresholds(strong, related):

    with pytest.raises(ValueError):

        RelevancePolicy(
            strong_threshold=strong,
            related_threshold=related
        )
