import pytest

from app.retrieval.reranker import Reranker


class FakeCrossEncoder:

    def predict(self, pairs):
        return [0.2, 0.9, 0.5]


@pytest.fixture
def reranker():
    instance = Reranker.__new__(Reranker)
    instance.model = FakeCrossEncoder()
    return instance


@pytest.fixture
def documents():
    return [
        {"document": {"text": "Machine learning is AI"}},
        {"document": {"text": "Deep learning uses neural networks"}},
        {"document": {"text": "Python is a programming language"}}
    ]


def test_rerank_documents(reranker, documents):

    results = reranker.rerank(
        "What is deep learning?",
        documents
    )

    assert len(results) == 3

    assert (
        results[0]["document"]["text"]
        == "Deep learning uses neural networks"
    )

    assert results[0]["rerank_score"] == 0.9


def test_empty_query(reranker, documents):

    with pytest.raises(ValueError):
        reranker.rerank("", documents)


def test_invalid_top_k(reranker, documents):

    with pytest.raises(ValueError):
        reranker.rerank(
            "What is AI?",
            documents,
            top_k=0
        )


def test_empty_documents(reranker):

    results = reranker.rerank(
        "What is AI?",
        []
    )

    assert results == []