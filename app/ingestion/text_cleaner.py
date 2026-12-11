import re
import unicodedata


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufeff\u200b-\u200d\u2060]")
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """
    Normalize extracted document text without damaging structure or meaning.

    - Applies NFKC Unicode normalization (fixes ligatures and compatibility chars).
    - Removes control and zero-width characters.
    - Repairs hyphenated line breaks across wrapped PDF lines.
    - Collapses redundant horizontal spaces while preserving paragraph breaks.
    """
    if not isinstance(text, str):
        return ""

    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\xa0", " ")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)

    lines = [
        _HORIZONTAL_WS_RE.sub(" ", line).strip()
        for line in cleaned.split("\n")
    ]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)

    return cleaned.strip()
