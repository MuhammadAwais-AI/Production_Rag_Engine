import numpy as np
import pytest

from app.retrieval.hybrid_retriever import HybridRetriever


# Fake embedding generator
class FakeEmbeddingGenerator:

    def generate_query_embedding(self, query):
        return np.array(
            [1.0, 0.0, 0.0],
            dtype=np.float32
        )


# Fake vector database
class FakeVectorStore:

    def search(self, query_embedding, top_k):
        return {
            "documents": [[
                "Deep learning uses neural networks",
                "Machine learning is a branch of AI"
            ]],
            "metadatas": [[
                {"source": "deep.pdf"},
                {"source": "machine.pdf"}
            ]],
            "distances": [[0.1, 0.2]]
        }


# Sample documents
@pytest.fixture
def documents():
    return [
        {
            "text": "Machine learning is a branch of AI",
            "metadata": {"source": "machine.pdf"}
        },
        {
            "text": "Deep learning uses neural networks",
            "metadata": {"source": "deep.pdf"}
        },
        {
            "text": "Natural language processing uses AI",
            "metadata": {"source": "nlp.pdf"}
        }
    ]


# Create retriever
@pytest.fixture
def retriever(documents):
    return HybridRetriever(
        documents=documents,
        vector_store=FakeVectorStore(),
        embedding_generator=FakeEmbeddingGenerator()
    )


# Test hybrid retrieval
def test_hybrid_retrieval(retriever):

    results = retriever.retrieve("machine learning")

    print("\n========== HYBRID RESULTS ==========")

    for result in results:
        print(
            "Text:", result["document"]["text"],
            "| Score:", result["score"],
            "| Sources:", result["retrieval_sources"]
        )

    print("\n========== BM25 RESULTS ==========")

    bm25_results = retriever.bm25_retriever.retrieve(
        "machine learning",
        top_k=3
    )

    for result in bm25_results:
        print(
            "Text:", result["document"]["text"],
            "| Score:", result["score"]
        )

    print("\n====================================")

    assert len(results) > 0

    # Every result must have a valid fusion score
    for result in results:
        assert result["score"] > 0

    # The results should be ranked by descending RRF score
    scores = [result["score"] for result in results]

    assert scores == sorted(scores, reverse=True)


# Test empty query
def test_empty_query(retriever):

    with pytest.raises(ValueError):
        retriever.retrieve("")


# Test invalid top_k
def test_invalid_top_k(retriever):

    with pytest.raises(ValueError):
        retriever.retrieve(
            "machine learning",
            top_k=0
        )


# Test empty documents
def test_empty_documents():

    with pytest.raises(ValueError):
        HybridRetriever(
            documents=[],
            vector_store=FakeVectorStore(),
            embedding_generator=FakeEmbeddingGenerator()
        )