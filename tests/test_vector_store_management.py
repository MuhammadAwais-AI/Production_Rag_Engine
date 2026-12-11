import numpy as np
import pytest

from app.vector_db.vector_store import VectorStore


@pytest.fixture
def store(tmp_path):
    return VectorStore(
        collection_name="test_mgmt",
        persist_directory=str(tmp_path / "chroma_mgmt"),
    )


def test_document_lifecycle_and_duplicate_detection(store):
    chunks_v1 = [
        {
            "text": "Chunk zero content.",
            "metadata": {"source": "policy.pdf", "chunk_index": 0, "file_hash": "hash_v1", "doc_type": "pdf"},
        },
        {
            "text": "Chunk one content.",
            "metadata": {"source": "policy.pdf", "chunk_index": 1, "file_hash": "hash_v1", "doc_type": "pdf"},
        },
    ]
    embeddings_v1 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    ids = store.add_documents(chunks_v1, embeddings_v1)
    assert ids == ["chunk_0_policy.pdf", "chunk_1_policy.pdf"]
    assert store.count() == 2
    assert store.document_count() == 1
    assert store.has_source("policy.pdf") is True
    assert store.find_source_by_hash("hash_v1") == "policy.pdf"
    assert store.find_source_by_hash("missing_hash") is None

    docs_list = store.list_documents()
    assert len(docs_list) == 1
    assert docs_list[0]["chunk_count"] == 2

    # Replace with a shorter v2
    chunks_v2 = [
        {
            "text": "Updated single chunk.",
            "metadata": {"source": "policy.pdf", "chunk_index": 0, "file_hash": "hash_v2", "doc_type": "pdf"},
        }
    ]
    embeddings_v2 = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    store.replace_document("policy.pdf", chunks_v2, embeddings_v2)

    assert store.count() == 1
    fetched = store.get_document_chunks("policy.pdf")
    assert len(fetched) == 1
    assert fetched[0]["text"] == "Updated single chunk."

    deleted = store.delete_by_source("policy.pdf")
    assert deleted == 1
    assert store.count() == 0
    assert store.document_count() == 0
