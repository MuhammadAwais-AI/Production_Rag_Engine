import pytest
from app.generation.rag_chain import RAGChain


class FakeRetrievalPipeline:

    def retrieve(self, query, candidate_k=20, top_k=5):
        return [
            {
                "document": {
                    "text": "Machine learning is a branch of artificial intelligence.",
                    "metadata": {"source": "machine_learning.pdf"}
                },
                "score": 0.95
            },
            {
                "document": {
                    "text": "Deep learning uses neural networks.",
                    "metadata": {"source": "deep_learning.pdf"}
                },
                "score": 0.90
            }
        ][:top_k]


class FakePromptBuilder:

    def build_prompt(self, query, documents):
        return {
            "system": "Answer using the provided context.",
            "user": query
        }


class FakeLLMClient:

    def generate(self, prompt):
        return "Machine learning is a branch of artificial intelligence."


@pytest.fixture
def rag_chain():
    return RAGChain(
        retrieval_pipeline=FakeRetrievalPipeline(),
        prompt_builder=FakePromptBuilder(),
        llm_client=FakeLLMClient()
    )


def test_rag_chain(rag_chain):
    result = rag_chain.run("What is machine learning?")

    assert "Machine learning" in result["answer"]
    assert len(result["sources"]) == 2
    assert len(result["retrieved_documents"]) == 2


def test_empty_query(rag_chain):
    with pytest.raises(ValueError):
        rag_chain.run("")


def test_invalid_top_k(rag_chain):
    with pytest.raises(ValueError):
        rag_chain.run("What is AI?", top_k=0)


def test_invalid_candidate_k(rag_chain):
    with pytest.raises(ValueError):
        rag_chain.run("What is AI?", candidate_k=0)


def test_empty_retrieval():
    class EmptyRetrievalPipeline:
        def retrieve(self, query, candidate_k=20, top_k=5):
            return []

    chain = RAGChain(
        retrieval_pipeline=EmptyRetrievalPipeline(),
        prompt_builder=FakePromptBuilder(),
        llm_client=FakeLLMClient()
    )

    result = chain.run("What is AI?")

    assert result["sources"] == []
    assert result["retrieved_documents"] == []
    assert "couldn't find relevant information" in result["answer"]