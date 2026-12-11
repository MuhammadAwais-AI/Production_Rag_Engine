import pytest

from app.evaluation.metrics import (
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
    evaluate_retrieval,
)


def test_recall_at_k():
    retrieved = ["A", "B", "C", "D"]
    relevant = {"A", "C"}

    assert recall_at_k(retrieved, relevant, 3) == 1.0


def test_reciprocal_rank():
    retrieved = ["A", "B", "C"]
    relevant = {"C"}

    assert reciprocal_rank(retrieved, relevant, 3) == 1 / 3


def test_ndcg_at_k():
    retrieved = ["A", "B", "C"]
    relevant = {"A", "C"}

    score = ndcg_at_k(retrieved, relevant, 3)

    assert 0 < score <= 1


def test_no_relevant_documents():
    retrieved = ["A", "B"]
    relevant = {"C"}

    assert recall_at_k(retrieved, relevant, 2) == 0.0
    assert reciprocal_rank(retrieved, relevant, 2) == 0.0
    assert ndcg_at_k(retrieved, relevant, 2) == 0.0


def test_empty_relevant_set():
    assert recall_at_k(["A"], set(), 5) == 0.0


def test_invalid_k():
    with pytest.raises(ValueError):
        recall_at_k(["A"], {"A"}, 0)


def test_evaluate_retrieval():
    result = evaluate_retrieval(
        retrieved=["A", "B", "C"],
        relevant={"A", "C"},
        k=3
    )

    assert result["recall@3"] == 1.0
    assert result["mrr@3"] == 1.0
    assert result["ndcg@3"] > 0