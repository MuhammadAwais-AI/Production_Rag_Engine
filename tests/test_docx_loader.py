from app.ingestion.docx_loader import load_docx


def test_docx_extraction():

    blocks = load_docx(
        "data/raw/sample.docx"
    )

    assert len(blocks) > 0

    first_block = blocks[0]

    assert "text" in first_block
    assert "metadata" in first_block

    assert len(first_block["text"]) > 0

    print("DOCX extraction successful!")
    print("Total blocks:", len(blocks))

    for block in blocks[:3]:
        print(block)