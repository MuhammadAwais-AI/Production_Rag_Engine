import re
from typing import Dict, List

from app.ingestion.text_cleaner import normalize_text

_SENTENCE_END_RE = re.compile(r"[.!?](?:[\"'\)\]]*)$")
_ATOMIC_BLOCK_TYPES = {"faq", "table_row", "table"}


def _split_large_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Split a large text block into overlapping chunks of up to `chunk_size` words.

    Prefers paragraph/sentence boundaries inside the trailing 25% of the window
    when punctuation is present, and falls back to exact word-window slicing.
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text] if words else []

    chunks: List[str] = []
    start = 0
    total_words = len(words)
    min_boundary_offset = max(1, int(chunk_size * 0.75))

    while start < total_words:
        end = min(start + chunk_size, total_words)

        if end < total_words:
            # Look backward in the last 25% of the window for a sentence boundary
            best_end = end
            for idx in range(end - 1, start + min_boundary_offset - 1, -1):
                if _SENTENCE_END_RE.search(words[idx]):
                    best_end = idx + 1
                    break
            end = best_end

        chunk_text = " ".join(words[start:end])
        if chunk_text:
            chunks.append(chunk_text)

        if end >= total_words:
            break

        step = max(1, (end - start) - overlap)
        start += step

    return chunks


def chunk_documents(
    documents: List[Dict],
    chunk_size: int = 500,
    overlap: int = 100,
) -> List[Dict]:
    """
    Clean and split extracted document blocks into indexed chunks.

    Preserves metadata, keeps short structured blocks (FAQs, table rows)
    intact when possible, and assigns sequential `chunk_index` values.
    """
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if (
        not isinstance(overlap, int)
        or isinstance(overlap, bool)
        or overlap < 0
        or overlap >= chunk_size
    ):
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    if not documents:
        return []

    chunks: List[Dict] = []
    chunk_index = 0

    for document in documents:
        raw_text = document.get("text", "")
        text = normalize_text(raw_text)
        if not text:
            continue

        metadata = dict(document.get("metadata") or {})
        block_type = metadata.get("block_type")
        words = text.split()

        if block_type in _ATOMIC_BLOCK_TYPES and len(words) <= chunk_size:
            chunk_meta = metadata.copy()
            chunk_meta["chunk_index"] = chunk_index
            chunks.append({
                "text": text,
                "metadata": chunk_meta,
            })
            chunk_index += 1
            continue

        for chunk_text in _split_large_text(text, chunk_size=chunk_size, overlap=overlap):
            chunk_meta = metadata.copy()
            chunk_meta["chunk_index"] = chunk_index
            chunks.append({
                "text": chunk_text,
                "metadata": chunk_meta,
            })
            chunk_index += 1

    return chunks
