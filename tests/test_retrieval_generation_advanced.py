from unittest.mock import Mock

import numpy as np
import pytest

from app.generation.context_formatter import ContextFormatter
from app.generation.llm_client import LLMClient, LLMError, LLMRateLimitError, LLMTimeoutError
from app.generation.rag_chain import RAGChain
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker


class _FakeEmbedder:
    def generate_query_embedding(self, query):
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


class _EmptyVectorStore:
    def search(self, query_embedding, top_k=5):
        return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}


class _PopulatedVectorStore:
    def search(self, query_embedding, top_k=5):
        return {
            "ids": [["chunk_0_doc.pdf"]],
            "documents": [["Hybrid retrieval merges vector and BM25 rankings."]],
            "metadatas": [[{"source": "doc.pdf", "page": "2", "chunk_index": "0"}]],
            "distances": [[0.1]],
        }


def test_hybrid_retriever_preserves_chunk_id_and_deduplicates():
    docs = [
        {
            "chunk_id": "chunk_0_doc.pdf",
            "text": "Hybrid retrieval merges vector and BM25 rankings.",
            "metadata": {"source": "doc.pdf", "page": "2", "chunk_index": "0"},
        },
        {
            "chunk_id": "chunk_1_doc.pdf",
            "text": "BM25 excels at exact keyword matching.",
            "metadata": {"source": "doc.pdf", "page": "3", "chunk_index": "1"},
        },
        {
            "chunk_id": "chunk_2_doc.pdf",
            "text": "Unrelated gardening tips about planting tomatoes.",
            "metadata": {"source": "garden.pdf", "page": "1", "chunk_index": "0"},
        },
    ]

    retriever = HybridRetriever(docs, _PopulatedVectorStore(), _FakeEmbedder())
    results = retriever.retrieve("hybrid retrieval BM25", top_k=5)

    assert len(results) == 2
    assert results[0]["chunk_id"] == "chunk_0_doc.pdf"
    assert set(results[0]["retrieval_sources"]) == {"vector", "bm25"}


def test_hybrid_retriever_handles_empty_vector_results_and_updates():
    docs = [{"chunk_id": "c1", "text": "Service target is 4 hours.", "metadata": {"source": "sla.docx"}}]
    retriever = HybridRetriever(docs, _EmptyVectorStore(), _FakeEmbedder())
    results = retriever.retrieve("service target 4 hours", top_k=3)

    assert len(results) == 1
    assert results[0]["retrieval_sources"] == ["bm25"]

    retriever.update_documents([])
    assert retriever.is_empty is True


def test_reranker_preserves_metadata_and_chunk_id():
    reranker = Reranker.__new__(Reranker)
    reranker.model = Mock()
    reranker.model.predict.return_value = [0.2, 0.95]

    candidates = [
        {"chunk_id": "c1", "document": {"text": "First", "metadata": {"source": "a.pdf"}}, "score": 0.5},
        {"chunk_id": "c2", "document": {"text": "Second", "metadata": {"source": "b.pdf"}}, "score": 0.4},
    ]

    reranked = reranker.rerank("query", candidates, top_k=2)
    assert reranked[0]["chunk_id"] == "c2"
    assert reranked[0]["document"]["metadata"]["source"] == "b.pdf"


def test_llm_client_retries_rate_limit_and_maps_errors():
    client = Mock()
    response = Mock()
    response.text = "Recovered answer."
    client.models.generate_content.side_effect = [
        RuntimeError("429 RESOURCE_EXHAUSTED"),
        response,
    ]

    llm = LLMClient(model="gemini-2.5-flash", client=client, max_retries=1, retry_backoff_seconds=0)
    assert llm.generate({"system": "Sys", "user": "Usr"}) == "Recovered answer."

    client.models.generate_content.side_effect = RuntimeError("429 rate limit exceeded")
    with pytest.raises(LLMRateLimitError):
        llm.generate({"system": "Sys", "user": "Usr"})

    client.models.generate_content.side_effect = TimeoutError("Request timed out")
    with pytest.raises(LLMTimeoutError):
        llm.generate({"system": "Sys", "user": "Usr"})

    client.models.generate_content.side_effect = ValueError("Unexpected failure")
    with pytest.raises(LLMError):
        llm.generate({"system": "Sys", "user": "Usr"})


def test_context_formatter_includes_location_headers_and_rag_chain_citations():
    formatter = ContextFormatter()
    docs = [
        {
            "chunk_id": "chunk_7_sample.docx",
            "score": 0.032,
            "rerank_score": 8.1,
            "retrieval_sources": ["vector", "bm25"],
            "document": {
                "text": "Request priority: High | Initial response target: Within 4 business hours",
                "metadata": {
                    "source": "sample.docx",
                    "section": "3. Support Team Service Targets",
                    "chunk_index": 7,
                },
            },
        }
    ]
    prompt = formatter.build_prompt("High priority target?", docs)
    assert "Source: sample.docx" in prompt["user"]
    assert "Section: 3. Support Team Service Targets" in prompt["user"]
    assert "Chunk: 7" in prompt["user"]

    pipeline = Mock()
    pipeline.retrieve.return_value = docs
    llm = Mock()
    llm.generate.return_value = "High priority requests have a 4 business hours target [Source: sample.docx]."

    chain = RAGChain(pipeline, formatter, llm)
    result = chain.run("High priority target?")
    assert result["sources"] == ["sample.docx"]
    assert len(result["citations"]) == 1
    assert result["citations"][0]["chunk_id"] == "chunk_7_sample.docx"
    assert result["citations"][0]["section"] == "3. Support Team Service Targets"
    assert result["retrieval_info"]["retrieved_count"] == 1
