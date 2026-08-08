"""Extract text and tables from 10-K style PDFs.

We use two libraries on purpose:
  * pymupdf (fitz)  -> fast, reliable running text, page by page
  * pdfplumber      -> better at pulling *tabular* data out of financial pages

Each returns page-scoped blocks so downstream chunking can keep a page number
for citations.
"""
from __future__ import annotations

from pathlib import Path

import fitz  # pymupdf
import pdfplumber


def _table_to_markdown(table: list[list]) -> str:
    rows = [[("" if c is None else str(c).strip()) for c in row] for row in table if row]
    if not rows:
        return ""
    header = rows[0]
    md = ["| " + " | ".join(header) + " |",
          "| " + " | ".join("---" for _ in header) + " |"]
    for r in rows[1:]:
        # pad/truncate to header width
        r = (r + [""] * len(header))[: len(header)]
        md.append("| " + " | ".join(r) + " |")
    return "\n".join(md)


def load_pdf(path: str | Path) -> list[dict]:
    """Return a list of blocks: {text, page, source, kind}."""
    path = Path(path)
    blocks: list[dict] = []

    # 1) running text via pymupdf
    doc = fitz.open(path)
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            blocks.append(
                {"text": text, "page": i, "source": path.name, "kind": "text"}
            )
    doc.close()

    # 2) tables via pdfplumber (kept as markdown so numbers stay aligned)
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            try:
                tables = page.extract_tables()
            except Exception:
                tables = []
            for t in tables or []:
                md = _table_to_markdown(t)
                if md and len(md) > 40:  # skip tiny/noise tables
                    blocks.append(
                        {"text": md, "page": i, "source": path.name, "kind": "table"}
                    )
    return blocks
