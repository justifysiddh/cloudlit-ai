"""Page-aware text chunking for CloudLit AI."""
from __future__ import annotations
from typing import Any


def chunk_text(
    pages: list[dict[str, Any]],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """Split PDF pages into overlapping chunks while preserving page offsets."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: list[dict[str, Any]] = []
    for page in pages:
        if "page_number" not in page or "text" not in page:
            raise ValueError("Each page must contain page_number and text")
        page_text = page["text"]
        if not isinstance(page_text, str):
            raise ValueError("Page text must be a string")
        page_text = page_text.strip()
        if not page_text:
            continue

        start = 0
        while start < len(page_text):
            end = min(start + chunk_size, len(page_text))
            if end < len(page_text):
                boundary = page_text.rfind(" ", start, end)
                if boundary > start + int(chunk_size * 0.6):
                    end = boundary

            chunk_value = page_text[start:end].strip()
            if chunk_value:
                chunks.append({
                    "chunk_id": len(chunks),
                    "text": chunk_value,
                    "page_number": page["page_number"],
                    "start_char": start,
                    "end_char": end,
                })
            if end >= len(page_text):
                break

            next_start = max(0, end - overlap)
            if next_start <= start:
                next_start = end
            start = next_start

    return chunks
