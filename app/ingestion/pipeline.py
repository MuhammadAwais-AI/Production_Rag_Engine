from pathlib import Path
from typing import Optional

from app.ingestion.chunker import chunk_documents
from app.ingestion.docx_loader import load_docx
from app.ingestion.pdf_loader import load_pdf


def ingest_file(
    file_path: str,
    chunk_size: int = 500,
    overlap: int = 100,
    source_name: Optional[str] = None,
) -> list[dict]:
    """
    Extract, normalize, and chunk a PDF or DOCX file.

    Args:
        file_path: Path to the document on disk.
        chunk_size: Maximum words per chunk.
        overlap: Word overlap between consecutive chunks.
        source_name: Optional canonical filename to store in metadata['source']
            (useful when ingesting from a temporary or UUID-named upload file).
    """
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    extension = path.suffix.lower()

    if extension == ".pdf":
        documents = load_pdf(str(path))
    elif extension == ".docx":
        documents = load_docx(str(path))
    else:
        raise ValueError(f"Unsupported file format: {extension}")

    if source_name:
        for doc in documents:
            metadata = dict(doc.get("metadata") or {})
            metadata["source"] = source_name
            doc["metadata"] = metadata

    return chunk_documents(
        documents,
        chunk_size=chunk_size,
        overlap=overlap,
    )
