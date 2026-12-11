import pymupdf

from app.ingestion.pdf_loader import load_pdf


def test_pdf_extraction(tmp_path):

    # Create a temporary PDF
    pdf_path = tmp_path / "machine_learning.pdf"

    doc = pymupdf.open()

    page = doc.new_page()

    page.insert_text(
        (72, 72),
        "Machine learning is a branch of artificial intelligence."
    )

    doc.save(str(pdf_path))
    doc.close()

    # Extract text
    pages = load_pdf(str(pdf_path))

    # Verify extraction
    assert len(pages) == 1

    assert (
        "Machine learning"
        in pages[0]["text"]
    )

    assert pages[0]["metadata"]["source"] == "machine_learning.pdf"