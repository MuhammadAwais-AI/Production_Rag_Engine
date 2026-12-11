import logging
import re
from pathlib import Path
from typing import Iterator

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.ingestion.text_cleaner import normalize_text

logger = logging.getLogger(__name__)

_FAQ_QUESTION_RE = re.compile(
    r"^\s*(?:Q(?:uestion)?\s*(?:\d+)?\s*[:.\-\)])\s*(.+)",
    re.IGNORECASE,
)
_FAQ_ANSWER_PREFIX_RE = re.compile(
    r"^\s*(?:A(?:nswer)?\s*[:.\-\)])\s*",
    re.IGNORECASE,
)
_HEADING_NUMBERED_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+\S+")


def _iter_block_items(document: Document) -> Iterator[Paragraph | Table]:
    """Yield Paragraph and Table objects in true document body order."""
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def _is_faq_question(text: str, style_name: str) -> bool:
    if _FAQ_QUESTION_RE.match(text):
        return True
    if "heading" in style_name.lower() and text.rstrip().endswith("?"):
        return True
    return False


def _is_heading(paragraph: Paragraph, text: str) -> bool:
    style_name = (paragraph.style.name if paragraph.style else "") or ""
    style_lower = style_name.lower()
    if _is_faq_question(text, style_name):
        return False
    if style_lower == "title" or style_lower.startswith("heading"):
        return True
    if _HEADING_NUMBERED_RE.match(text) and len(text.split()) <= 12 and not text.endswith("."):
        return True
    return False


def _extract_table_blocks(
    table: Table,
    source_name: str,
    table_index: int,
    current_section: str | None,
) -> list[dict]:
    """
    Extract DOCX table rows while binding column headers to each data row.

    This ensures a query about a specific row (e.g., High priority target)
    retrieves that row directly rather than matching only the header row.
    """
    rows: list[list[str]] = []

    for row in table.rows:
        # Deduplicate horizontally merged cells sharing the same XML element
        cells: list[str] = []
        seen_tcs = set()
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tcs:
                continue
            seen_tcs.add(tc_id)
            cells.append(normalize_text(cell.text))

        if any(cell for cell in cells):
            rows.append(cells)

    if not rows:
        return []

    blocks: list[dict] = []

    if len(rows) == 1:
        row_text = " | ".join(c for c in rows[0] if c)
        if current_section:
            row_text = f"Section: {current_section}\n{row_text}"
        metadata = {
            "source": source_name,
            "doc_type": "docx",
            "table_index": table_index,
            "row_index": 1,
            "block_type": "table_row",
        }
        if current_section:
            metadata["section"] = current_section
        blocks.append({"text": row_text, "metadata": metadata})
        return blocks

    headers = rows[0]

    for row_index, row_cells in enumerate(rows[1:], start=2):
        paired_parts: list[str] = []
        for col_idx, cell_value in enumerate(row_cells):
            if not cell_value:
                continue
            header = headers[col_idx] if col_idx < len(headers) else ""
            if header:
                paired_parts.append(f"{header}: {cell_value}")
            else:
                paired_parts.append(cell_value)

        if not paired_parts:
            continue

        row_text = " | ".join(paired_parts)
        if current_section:
            row_text = f"Section: {current_section}\n{row_text}"

        metadata = {
            "source": source_name,
            "doc_type": "docx",
            "table_index": table_index,
            "row_index": row_index,
            "block_type": "table_row",
        }
        if current_section:
            metadata["section"] = current_section

        blocks.append({
            "text": row_text,
            "metadata": metadata,
        })

    return blocks


def load_docx(file_path: str) -> list[dict]:
    """
    Extract structured text blocks from a DOCX document in reading order.

    Preserves headings/section context, keeps FAQ question-answer pairs
    together, and binds table column headers to each data row.
    """
    docx_path = Path(file_path)

    if not docx_path.exists() or not docx_path.is_file():
        raise FileNotFoundError(f"DOCX file not found: {docx_path}")

    if docx_path.suffix.lower() != ".docx":
        raise ValueError("Only DOCX files are supported.")

    if docx_path.stat().st_size == 0:
        raise ValueError(f"DOCX file is empty: {docx_path.name}")

    try:
        document = Document(str(docx_path))
    except Exception as error:
        logger.exception("Failed to open DOCX file: %s", docx_path.name)
        raise RuntimeError(f"Could not process DOCX: {error}") from error

    extracted_blocks: list[dict] = []
    current_section: str | None = None
    pending_heading: str | None = None
    pending_faq_question: str | None = None
    pending_faq_answers: list[str] = []
    pending_faq_block_index: int | None = None

    block_index = 0
    table_index = 0

    def flush_faq() -> None:
        nonlocal pending_faq_question, pending_faq_answers, pending_faq_block_index
        if pending_faq_question is None:
            return

        if pending_faq_answers:
            first_ans = pending_faq_answers[0]
            if not _FAQ_ANSWER_PREFIX_RE.match(first_ans):
                pending_faq_answers[0] = f"A: {first_ans}"
            answer_text = "\n".join(pending_faq_answers)
            full_text = f"{pending_faq_question}\n{answer_text}"
        else:
            full_text = pending_faq_question

        if current_section:
            full_text = f"Section: {current_section}\n{full_text}"

        metadata = {
            "source": docx_path.name,
            "doc_type": "docx",
            "block_index": pending_faq_block_index,
            "block_type": "faq",
        }
        if current_section:
            metadata["section"] = current_section

        extracted_blocks.append({
            "text": full_text,
            "metadata": metadata,
        })

        pending_faq_question = None
        pending_faq_answers = []
        pending_faq_block_index = None

    def flush_orphan_heading() -> None:
        nonlocal pending_heading, block_index
        if pending_heading is None:
            return
        block_index += 1
        metadata = {
            "source": docx_path.name,
            "doc_type": "docx",
            "block_index": block_index,
            "block_type": "heading",
            "section": pending_heading,
        }
        extracted_blocks.append({
            "text": pending_heading,
            "metadata": metadata,
        })
        pending_heading = None

    for item in _iter_block_items(document):
        if isinstance(item, Table):
            flush_faq()
            # Keep pending_heading attached via current_section on table rows
            pending_heading = None
            table_index += 1
            table_blocks = _extract_table_blocks(
                table=item,
                source_name=docx_path.name,
                table_index=table_index,
                current_section=current_section,
            )
            extracted_blocks.extend(table_blocks)
            continue

        text = normalize_text(item.text)
        if not text:
            continue

        style_name = (item.style.name if item.style else "") or ""

        if _is_faq_question(text, style_name):
            flush_faq()
            pending_heading = None
            block_index += 1
            pending_faq_question = text
            pending_faq_answers = []
            pending_faq_block_index = block_index
            continue

        if _is_heading(item, text):
            flush_faq()
            # If the previous heading had no body before this heading, only emit
            # if it was a document title or top-level header with content.
            if pending_heading is not None and len(extracted_blocks) == 0:
                flush_orphan_heading()
            current_section = text
            pending_heading = text
            continue

        if pending_faq_question is not None:
            pending_faq_answers.append(text)
            continue

        block_index += 1
        block_text = text
        if pending_heading is not None:
            block_text = f"{pending_heading}\n{text}"
            pending_heading = None

        metadata = {
            "source": docx_path.name,
            "doc_type": "docx",
            "block_index": block_index,
            "block_type": "paragraph",
        }
        if current_section:
            metadata["section"] = current_section

        extracted_blocks.append({
            "text": block_text,
            "metadata": metadata,
        })

    flush_faq()
    # If the document ends on a heading with no following body, don't discard it
    if pending_heading is not None:
        flush_orphan_heading()

    logger.info(
        "Extracted %d content blocks from %s",
        len(extracted_blocks),
        docx_path.name,
    )

    return extracted_blocks
