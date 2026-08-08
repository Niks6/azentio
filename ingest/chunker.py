"""Section-aware chunking.

Tables are kept whole (splitting a financial table destroys it). Running text
is split on blank lines / section-ish headers into ~CHUNK_TOKENS word windows
with a small overlap so context isn't cut mid-thought.
"""
from __future__ import annotations

import re

from config import CHUNK_OVERLAP, CHUNK_TOKENS

_HEADER = re.compile(r"^(item\s+\d+[a-z]?\.|part\s+[ivx]+|[A-Z][A-Z \-]{6,})\s*$", re.I | re.M)


def _split_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i : i + size]))
        i += size - overlap
    return out


def chunk_block(block: dict) -> list[dict]:
    """Split one loaded block into retrieval-sized chunks, preserving metadata."""
    text = block["text"]

    # tables: keep intact
    if block.get("kind") == "table":
        return [dict(block, text=text)]

    # text: break on headers first, then window each section
    parts = _HEADER.split(text)
    sections = [p for p in parts if p and p.strip()]
    if not sections:
        sections = [text]

    chunks: list[dict] = []
    for sec in sections:
        for piece in _split_words(sec.strip(), CHUNK_TOKENS, CHUNK_OVERLAP):
            if len(piece.strip()) < 30:
                continue
            chunks.append(dict(block, text=piece))
    return chunks
