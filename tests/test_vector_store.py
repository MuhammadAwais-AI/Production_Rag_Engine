import numpy as np
import pytest

from app.vector_db.vector_store import VectorStore


@pytest.fixture
def store(tmp_path):
    return VectorStore(
        collection_name="test_collection",
        persist_directory=str(tmp_path)
    )


def test_add_and_search_documents(store):

    chunks = [
        {
            "text": "Artificial Intelligence is transforming technology.",
            "metadata": {"source": "ai.txt"}
        },
        {
            "text": "Python is used for machine learning.",
            "metadata": {"source": "python.txt"}
        }
    ]

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])

    store.add_documents(chunks, embeddings)

    assert store.count() == 2

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=2
    )

    assert len(results["ids"][0]) == 2
    assert results["documents"][0][0] == chunks[0]["text"]


def test_empty_store(store):

    assert store.count() == 0

    results = store.search(
        np.array([1.0, 0.0, 0.0])
    )

    assert results["ids"] == [[]]


def test_invalid_top_k(store):

    with pytest.raises(ValueError):
        store.search(
            np.array([1.0, 0.0, 0.0]),
            top_k=0
        )


def test_mismatched_embeddings(store):

    chunks = [
        {"text": "Test document", "metadata": {}}
    ]

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])

    with pytest.raises(ValueError):
        store.add_documents(chunks, embeddings)


def test_invalid_embedding_values(store):

    chunks = [
        {"text": "Test document", "metadata": {}}
    ]

    embeddings = np.array([
        [float("nan"), 0.0, 1.0]
    ])

    with pytest.raises(ValueError):
        store.add_documents(chunks, embeddings)