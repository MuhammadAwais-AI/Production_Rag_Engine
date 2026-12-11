from app.ingestion.chunker import chunk_documents


def test_chunk_documents():
    documents = [
        {
            "text": " ".join([f"word{i}" for i in range(1200)]),
            "metadata": {"source": "sample.docx"}
        }
    ]

    chunks = chunk_documents(
        documents,
        chunk_size=500,
        overlap=100
    )

    assert len(chunks) == 3
    assert chunks[0]["metadata"]["source"] == "sample.docx"
    assert len(chunks[0]["text"].split()) == 500
    assert len(chunks[1]["text"].split()) == 500

    print("Chunking successful!")
    print("Total chunks:", len(chunks))


def test_empty_documents():
    assert chunk_documents([]) == []


def test_invalid_chunk_size():
    try:
        chunk_documents([], chunk_size=0)
        assert False
    except ValueError:
        pass