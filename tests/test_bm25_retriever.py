import pytest

from app.retrieval.bm25_retriever import BM25Retriever


@pytest.fixture
def documents():
    return [
        {
            "text": "Machine learning is a branch of artificial intelligence",
            "metadata": {"source": "ml.pdf"}
        },
        {
            "text": "Deep learning uses neural networks",
            "metadata": {"source": "dl.pdf"}
        },
        {
            "text": "Natural language processing works with human language",
            "metadata": {"source": "nlp.pdf"}
        }
    ]


def test_bm25_retrieval(documents):

    retriever = BM25Retriever(documents)

    results = retriever.retrieve("machine learning")

    assert len(results) > 0
    assert "machine learning" in results[0]["document"]["text"].lower()


def test_empty_query(documents):

    retriever = BM25Retriever(documents)

    with pytest.raises(ValueError):
        retriever.retrieve("")


def test_invalid_top_k(documents):

    retriever = BM25Retriever(documents)

    with pytest.raises(ValueError):
        retriever.retrieve("machine learning", top_k=0)


def test_empty_documents():

    with pytest.raises(ValueError):
        BM25Retriever([])