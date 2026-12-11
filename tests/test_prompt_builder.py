import pytest
from app.generation.prompt_builder import PromptBuilder


@pytest.fixture
def builder():
    return PromptBuilder()


@pytest.fixture
def documents():
    return [
        {
            "document": {
                "text": "Machine learning is a branch of artificial intelligence.",
                "metadata": {"source": "ml.pdf"}
            }
        },
        {
            "document": {
                "text": "Deep learning uses neural networks.",
                "metadata": {"source": "dl.pdf"}
            }
        }
    ]


def test_build_prompt(builder, documents):
    result = builder.build_prompt(
        "What is machine learning?",
        documents
    )

    assert "Machine learning" in result["user"]
    assert "ml.pdf" in result["user"]
    assert "Deep learning" in result["user"]
    assert "provided context" in result["system"]


def test_empty_query(builder, documents):
    with pytest.raises(ValueError):
        builder.build_prompt("", documents)


def test_invalid_documents(builder):
    with pytest.raises(ValueError):
        builder.build_prompt("What is AI?", "invalid")


def test_empty_documents(builder):
    result = builder.build_prompt("What is AI?", [])

    assert "Question:" in result["user"]
    assert "What is AI?" in result["user"]


def test_invalid_document_text(builder):
    documents = [
        {"document": {"text": "", "metadata": {}}}
    ]

    with pytest.raises(ValueError):
        builder.build_prompt("What is AI?", documents)