import numpy as np
import pytest

from app.retrieval.retriever import Retriever


class FakeEmbeddingGenerator:
    def generate_query_embedding(self, query):
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


class FakeVectorStore:
    def search(self, query_embedding, top_k):
        return {
            "documents": [["AI is a branch of computer science"]],
            "metadatas": [[{"source": "sample.pdf"}]],
            "distances": [[0.1]]
        }


def test_retrieve_documents():
    retriever = Retriever(
        vector_store=FakeVectorStore(),
        embedding_generator=FakeEmbeddingGenerator()
    )

    results = retriever.retrieve("What is AI?", top_k=3)

    assert results["documents"][0][0] == (
        "AI is a branch of computer science"
    )


def test_empty_query():
    retriever = Retriever(
        vector_store=FakeVectorStore(),
        embedding_generator=FakeEmbeddingGenerator()
    )

    with pytest.raises(ValueError):
        retriever.retrieve("")


def test_invalid_top_k():
    retriever = Retriever(
        vector_store=FakeVectorStore(),
        embedding_generator=FakeEmbeddingGenerator()
    )

    with pytest.raises(ValueError):
        retriever.retrieve("What is AI?", top_k=0)