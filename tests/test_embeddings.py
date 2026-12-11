import pytest

from app.embedding.embeddings import EmbeddingGenerator


@pytest.fixture(scope="module")
def generator():
    return EmbeddingGenerator()


def test_generate_embeddings(generator):

    texts = [
        "Artificial Intelligence is transforming industries.",
        "Machine learning is a branch of AI.",
        "Python is a programming language."
    ]

    embeddings = generator.generate_embeddings(texts)

    assert len(embeddings) == 3

    assert len(embeddings[0]) == 384

    assert all(isinstance(value, float)
               for value in embeddings[0])

    print("Embedding generation successful!")


def test_generate_query_embedding(generator):

    query = "What is artificial intelligence?"

    embedding = generator.generate_query_embedding(query)

    assert len(embedding) == 384

    print("Query embedding successful!")


def test_empty_text_list(generator):

    with pytest.raises(ValueError):
        generator.generate_embeddings([])


def test_empty_query(generator):

    with pytest.raises(ValueError):
        generator.generate_query_embedding("")