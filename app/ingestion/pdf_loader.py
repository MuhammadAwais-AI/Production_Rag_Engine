import logging
from pathlib import Path

import pymupdf

from app.ingestion.text_cleaner import normalize_text

logger = logging.getLogger(__name__)


def load_pdf(file_path: str) -> list[dict]:
    """
    Extract normalized text from a PDF file page by page.

    Args:
        file_path: Path to the PDF document.

    Returns:
        A list of dictionaries containing page text and document metadata.
    """
    pdf_path = Path(file_path)

    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if pdf_path.stat().st_size == 0:
        raise ValueError(f"PDF file is empty: {pdf_path.name}")

    extracted_pages: list[dict] = []

    try:
        with pymupdf.open(pdf_path) as pdf:
            if pdf.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported.")

            total_pages = len(pdf)
            if total_pages == 0:
                logger.warning("PDF contains 0 pages: %s", pdf_path.name)
                return []

            logger.info("Processing PDF: %s (%d pages)", pdf_path.name, total_pages)

            for page_number, page in enumerate(pdf, start=1):
                raw_text = page.get_text("text") or ""
                text = normalize_text(raw_text)

                if not text:
                    logger.warning(
                        "Page %d of %s has no extractable text (possibly scanned/image-only).",
                        page_number,
                        pdf_path.name,
                    )
                    continue

                extracted_pages.append({
                    "text": text,
                    "metadata": {
                        "source": pdf_path.name,
                        "doc_type": "pdf",
                        "page": page_number,
                        "total_pages": total_pages,
                    },
                })

        if not extracted_pages:
            logger.warning(
                "No extractable text found in PDF %s (document may be scanned or image-only).",
                pdf_path.name,
            )
        else:
            logger.info(
                "Successfully extracted %d/%d pages from %s.",
                len(extracted_pages),
                total_pages,
                pdf_path.name,
            )

        return extracted_pages

    except (FileNotFoundError, ValueError):
        raise

    except Exception as error:
        logger.exception("PDF extraction failed for %s.", pdf_path.name)
        raise RuntimeError(f"Could not process PDF: {error}") from error
