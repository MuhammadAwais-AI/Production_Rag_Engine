from app.ingestion.pipeline import ingest_file


def test_docx_pipeline():

    chunks = ingest_file("data/raw/sample.docx")

    assert len(chunks) > 0

    for chunk in chunks:
        assert "text" in chunk
        assert "metadata" in chunk
        assert len(chunk["text"]) > 0

    print("DOCX pipeline successful!")
    print("Total chunks:", len(chunks))