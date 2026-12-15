import pytest

from app.retrieval.retrieval_pipeline import RetrievalPipeline


class FakeHybridRetriever:
    def retrieve(self, query, top_k=20):
        return [
            {
                "document": {"text": "Machine learning is a branch of AI"},
                "score": 0.05
            },
            {
                "document": {"text": "Deep learning uses neural networks"},
                "score": 0.04
            }
        ][:top_k]


class FakeReranker:
    def rerank(self, query, documents, top_k=5):
        results = sorted(
            documents,
            key=lambda x: x["score"],
            reverse=True
        )
        return results[:top_k]


@pytest.fixture
def pipeline():
    return RetrievalPipeline(
        hybrid_retriever=FakeHybridRetriever(),
        reranker=FakeReranker()
    )


def test_retrieval_pipeline(pipeline):
    results = pipeline.retrieve("machine learning")

    assert len(results) == 2
    assert results[0]["score"] > 0


def test_top_k_limit(pipeline):
    results = pipeline.retrieve(
        "machine learning",
        candidate_k=2,
        top_k=1
    )

    assert len(results) == 1


def test_empty_query(pipeline):
    with pytest.raises(ValueError):
        pipeline.retrieve("")


def test_invalid_top_k(pipeline):
    with pytest.raises(ValueError):
        pipeline.retrieve("machine learning", top_k=0)


def test_empty_candidates():
    class EmptyRetriever:
        def retrieve(self, query, top_k=20):
            return []

    pipeline = RetrievalPipeline(
        hybrid_retriever=EmptyRetriever(),
        reranker=FakeReranker()
    )

    assert pipeline.retrieve("machine learning") == []


def test_retrieval_pipeline_without_reranker():
    pipeline = RetrievalPipeline(
        hybrid_retriever=FakeHybridRetriever(),
        reranker=None,
    )

    results = pipeline.retrieve("machine learning", candidate_k=2, top_k=1)

    assert len(results) == 1
    assert results[0]["document"]["text"] == "Machine learning is a branch of AI"