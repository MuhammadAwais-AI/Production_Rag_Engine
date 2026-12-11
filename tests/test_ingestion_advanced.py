import pymupdf
import pytest
from docx import Document

from app.ingestion.chunker import chunk_documents
from app.ingestion.docx_loader import load_docx
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.pipeline import ingest_file
from app.ingestion.text_cleaner import normalize_text


def test_normalize_text_cleans_whitespace_and_artifacts():
    raw = "Intro\u200bduction\xa0to\x00   RAG-\nbased\n\n\n\nsystems."
    cleaned = normalize_text(raw)
    assert cleaned == "Introduction to RAGbased\n\nsystems."


def test_pdf_scanned_and_corrupted_handling(tmp_path):
    # Blank / scanned-like PDF (no text layer)
    blank_pdf = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(blank_pdf))
    doc.close()

    assert load_pdf(str(blank_pdf)) == []

    # Corrupted PDF
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nnot-a-valid-pdf-body")
    with pytest.raises(RuntimeError):
        load_pdf(str(bad_pdf))

    # Missing PDF
    with pytest.raises(FileNotFoundError):
        load_pdf(str(tmp_path / "missing.pdf"))

    # Wrong extension
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        load_pdf(str(txt_file))


def test_docx_table_and_faq_extraction(tmp_path):
    docx_path = tmp_path / "structured.docx"
    doc = Document()
    doc.add_heading("1. Service Targets", level=1)
    table = doc.add_table(rows=3, cols=3)
    headers = ["Priority", "Target", "Example"]
    row1 = ["High", "4 hours", "Feature down"]
    row2 = ["Normal", "1 business day", "How-to question"]
    for idx, text in enumerate(headers):
        table.rows[0].cells[idx].text = text
    for idx, text in enumerate(row1):
        table.rows[1].cells[idx].text = text
    for idx, text in enumerate(row2):
        table.rows[2].cells[idx].text = text

    doc.add_heading("2. FAQ", level=1)
    doc.add_heading("Q: Why use citations?", level=2)
    doc.add_paragraph("Citations let users verify answers.")
    doc.save(str(docx_path))

    blocks = load_docx(str(docx_path))
    table_blocks = [b for b in blocks if b["metadata"]["block_type"] == "table_row"]
    faq_blocks = [b for b in blocks if b["metadata"]["block_type"] == "faq"]

    assert len(table_blocks) == 2
    assert "Priority: High" in table_blocks[0]["text"]
    assert "Target: 4 hours" in table_blocks[0]["text"]
    assert table_blocks[0]["metadata"]["section"] == "1. Service Targets"

    assert len(faq_blocks) == 1
    assert "Q: Why use citations?" in faq_blocks[0]["text"]
    assert "A: Citations let users verify answers." in faq_blocks[0]["text"]


def test_docx_corrupted_and_missing_handling(tmp_path):
    bad_docx = tmp_path / "bad.docx"
    bad_docx.write_bytes(b"not a zip archive")
    with pytest.raises(RuntimeError):
        load_docx(str(bad_docx))

    with pytest.raises(FileNotFoundError):
        load_docx(str(tmp_path / "missing.docx"))


def test_chunker_sentence_boundaries_and_atomic_blocks():
    prose = " ".join(f"Sentence {i} explains RAG retrieval clearly." for i in range(40))
    docs = [
        {"text": prose, "metadata": {"source": "guide.pdf", "block_type": "paragraph"}},
        {
            "text": "Q: What is RAG?\nA: Retrieval-Augmented Generation.",
            "metadata": {"source": "guide.pdf", "block_type": "faq"},
        },
    ]

    chunks = chunk_documents(docs, chunk_size=30, overlap=5)
    assert len(chunks) > 2
    assert [c["metadata"]["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert chunks[-1]["text"] == "Q: What is RAG?\nA: Retrieval-Augmented Generation."


def test_ingest_file_canonical_source_name(tmp_path):
    pdf_path = tmp_path / "temp_uuid_1234.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Canonical source test content.")
    doc.save(str(pdf_path))
    doc.close()

    chunks = ingest_file(str(pdf_path), source_name="user_manual.pdf")
    assert len(chunks) == 1
    assert chunks[0]["metadata"]["source"] == "user_manual.pdf"
    assert chunks[0]["metadata"]["doc_type"] == "pdf"
    assert chunks[0]["metadata"]["page"] == 1
    assert chunks[0]["metadata"]["chunk_index"] == 0
