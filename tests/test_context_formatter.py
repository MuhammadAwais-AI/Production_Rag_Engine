import pytest

from app.generation.context_formatter import ContextFormatter


@pytest.fixture
def formatter():
    return ContextFormatter()


@pytest.fixture
def documents():
    return [
        {
            "document": {
                "text": "Artificial Intelligence builds intelligent systems.",
                "metadata": {"source": "ai_guide.pdf"}
            },
            "score": 0.95
        },
        {
            "document": {
                "text": "Machine Learning is a subfield of AI.",
                "metadata": {"source": "ml_guide.pdf"}
            },
            "score": 0.90
        }
    ]


def test_build_prompt(formatter, documents):
    result = formatter.build_prompt(
        "What is AI?",
        documents
    )

    assert "Artificial Intelligence" in result["user"]
    assert "ai_guide.pdf" in result["user"]
    assert "system" in result
    assert "user" in result


def test_empty_query(formatter, documents):
    with pytest.raises(ValueError):
        formatter.build_prompt("", documents)


def test_empty_documents(formatter):
    with pytest.raises(ValueError):
        formatter.build_prompt("What is AI?", [])


def test_invalid_documents(formatter):
    with pytest.raises(ValueError):
        formatter.build_prompt("What is AI?", "invalid")


def test_context_limit():
    formatter = ContextFormatter(max_context_chars=100)

    documents = [
        {
            "document": {
                "text": "Artificial Intelligence " * 100,
                "metadata": {"source": "ai.pdf"}
            }
        }
    ]

    result = formatter.build_prompt("What is AI?", documents)

    context = result["user"].split("QUESTION:")[0].split("CONTEXT:")[1]

    assert len(context) <= 150