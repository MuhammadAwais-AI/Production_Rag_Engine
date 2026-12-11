import io
from unittest.mock import Mock

import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.api.dependencies import UnconfiguredLLMClient
from app.api.main import create_app
from app.core.config import Settings
from app.generation.llm_client import LLMRateLimitError, LLMTimeoutError


class _FakeEmbeddingGenerator:
    model_name = "fake-minilm"
    device = "cpu"

    def generate_embeddings(self, texts, batch_size=None):
        return [[1.0, 0.0, 0.0, float(i + 1)] for i, _ in enumerate(texts)]

    def generate_query_embedding(self, query):
        return [1.0, 0.0, 0.0, 1.0]


class _FakeReranker:
    model_name = "fake-cross-encoder"
    device = "cpu"

    def rerank(self, query, documents, top_k=5):
        results = []
        for idx, item in enumerate(documents[:top_k]):
            copied = item.copy()
            copied["rerank_score"] = 10.0 - idx
            results.append(copied)
        return results


def _make_docx_bytes(text: str) -> bytes:
    doc = Document()
    doc.add_heading("1. Overview", level=1)
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    settings = Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection_name="test_api_collection",
        upload_dir=str(tmp_path / "uploads"),
        max_file_size_mb=1,
        gemini_api_key="dummy-test-key",
    )

    monkeypatch.setattr(
        "app.api.dependencies.EmbeddingGenerator",
        lambda **kwargs: _FakeEmbeddingGenerator(),
    )
    monkeypatch.setattr(
        "app.api.dependencies.Reranker",
        lambda **kwargs: _FakeReranker(),
    )

    fake_llm = Mock()
    fake_llm.model = "gemini-2.5-flash"
    fake_llm.is_configured = True
    fake_llm.generate.return_value = "RAG stands for Retrieval-Augmented Generation [Source: guide.docx]."
    monkeypatch.setattr(
        "app.api.dependencies.LLMClient",
        lambda **kwargs: fake_llm,
    )

    app = create_app(settings=settings)
    with TestClient(app) as client:
        yield client, fake_llm


def test_health_endpoint(api_client):
    client, _ = api_client
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["components"]["vector_store"]["total_chunks"] == 0
    assert body["components"]["llm"]["configured"] is True


def test_upload_ask_manage_delete_flow(api_client):
    client, _ = api_client

    # Upload DOCX
    docx_bytes = _make_docx_bytes("RAG stands for Retrieval-Augmented Generation.")
    resp = client.post(
        "/upload",
        files={
            "file": (
                "guide.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["filename"] == "guide.docx"
    assert data["chunks_added"] == 1
    assert data["total_documents"] == 1

    # Duplicate upload (same hash) -> 409
    dup_resp = client.post(
        "/upload",
        files={
            "file": (
                "guide_copy.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert dup_resp.status_code == 409

    # Upload PDF
    pdf_bytes = _make_pdf_bytes("FastAPI powers the Production RAG Engine REST API.")
    pdf_resp = client.post(
        "/upload",
        files={"file": ("api.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_resp.status_code == 201
    assert pdf_resp.json()["total_documents"] == 2

    # List documents
    list_resp = client.get("/documents")
    assert list_resp.status_code == 200
    assert list_resp.json()["total_documents"] == 2

    # Document details
    detail_resp = client.get("/documents/guide.docx")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["chunk_count"] == 1

    # Ask question
    ask_resp = client.post(
        "/ask",
        json={"query": "What does RAG stand for?", "candidate_k": 5, "top_k": 3},
    )
    assert ask_resp.status_code == 200
    ask_body = ask_resp.json()
    assert "Retrieval-Augmented Generation" in ask_body["answer"]
    assert "guide.docx" in ask_body["sources"]
    assert len(ask_body["citations"]) >= 1
    assert ask_body["retrieval_info"]["top_k"] == 3

    # Reindex
    reindex_resp = client.post("/documents/guide.docx/reindex")
    assert reindex_resp.status_code == 200
    assert reindex_resp.json()["chunks_indexed"] == 1

    # Delete
    del_resp = client.delete("/documents/guide.docx")
    assert del_resp.status_code == 200
    assert del_resp.json()["total_documents"] == 1
    assert client.get("/documents/guide.docx").status_code == 404


def test_upload_validation_errors(api_client):
    client, _ = api_client

    # Unsupported extension
    resp = client.post(
        "/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400

    # Empty file
    resp = client.post(
        "/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert resp.status_code == 400

    # Signature mismatch (text disguised as PDF)
    resp = client.post(
        "/upload",
        files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")},
    )
    assert resp.status_code == 400

    # Oversized file (> 1 MB limit in test settings)
    oversized = b"%PDF-" + b"x" * (1024 * 1024 + 50)
    resp = client.post(
        "/upload",
        files={"file": ("big.pdf", oversized, "application/pdf")},
    )
    assert resp.status_code == 413


def test_ask_validation_and_llm_error_mapping(api_client):
    client, fake_llm = api_client

    # top_k > candidate_k
    resp = client.post(
        "/ask",
        json={"query": "Test?", "candidate_k": 3, "top_k": 5},
    )
    assert resp.status_code == 422

    # Empty query
    resp = client.post("/ask", json={"query": ""})
    assert resp.status_code == 422

    # Upload a doc so retrieval reaches LLM
    client.post(
        "/upload",
        files={"file": ("sample.pdf", _make_pdf_bytes("Test content for LLM errors."), "application/pdf")},
    )

    fake_llm.generate.side_effect = LLMRateLimitError("Rate limit")
    assert client.post("/ask", json={"query": "Test?"}).status_code == 429

    fake_llm.generate.side_effect = LLMTimeoutError("Timed out")
    assert client.post("/ask", json={"query": "Test?"}).status_code == 504

    client.app.state.rag_chain.llm_client = UnconfiguredLLMClient()
    assert client.post("/ask", json={"query": "Test?"}).status_code == 503
