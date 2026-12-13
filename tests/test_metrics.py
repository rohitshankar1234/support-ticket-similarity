
import pytest

from src.metrics import (
    hit_at_k,
    reciprocal_rank,
    precision_at_k
)


def test_hit_at_one():

    assert hit_at_k(
        ["T-1", "T-2", "T-3"],
        ["T-1"],
        k=1
    ) == 1


def test_hit_at_three():

    assert hit_at_k(
        ["T-1", "T-2", "T-3"],
        ["T-3"],
        k=3
    ) == 1


def test_missing_relevant_ticket():

    assert hit_at_k(
        ["T-1", "T-2"],
        ["T-3"],
        k=3
    ) == 0


@pytest.mark.parametrize(
    "retrieved, expected",
    [
        (["T-1", "T-2", "T-3"], 1.0),
        (["T-2", "T-1", "T-3"], 0.5),
        (["T-2", "T-3", "T-1"], 1 / 3),
        (["T-2", "T-3"], 0.0)
    ]
)
def test_reciprocal_rank(retrieved, expected):

    assert reciprocal_rank(
        retrieved,
        ["T-1"],
        k=3
    ) == pytest.approx(expected)


def test_precision_at_three():

    assert precision_at_k(
        ["T-1", "T-2", "T-3"],
        ["T-1", "T-2"],
        k=3
    ) == pytest.approx(2 / 3)


def test_empty_results():

    assert hit_at_k([], ["T-1"]) == 0

    assert reciprocal_rank([], ["T-1"]) == 0

    assert precision_at_k([], ["T-1"]) == 0
