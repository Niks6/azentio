"""Offline ingestion pipeline. Run once (or whenever data changes):

    python -m ingest.build_index

Pipeline:  load (pdf/excel) -> scrub injections -> chunk -> classify (RBAC tag)
           -> embed + store in Chroma -> metrics -> per-file understanding files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from config import DATA_DIR, UNDERSTANDING_DIR
from ingest.chunker import chunk_block
from ingest.classifier import classify, scrub_injection
from ingest.excel_loader import load_excel
from ingest.pdf_loader import load_pdf
from store import metrics_db, vectordb


def _cid(source: str, i: int, text: str) -> str:
    h = hashlib.md5(f"{source}:{i}:{text[:80]}".encode()).hexdigest()[:12]
    return f"{source}:{i}:{h}"


def ingest_file(path: Path) -> dict:
    suffix = path.suffix.lower()
    metric_rows: list[dict] = []
    if suffix == ".pdf":
        blocks = load_pdf(path)
    elif suffix in (".xlsx", ".xls", ".csv"):
        blocks, metric_rows = load_excel(path)
    else:
        return {"source": path.name, "skipped": True}

    ids, texts, metas = [], [], []
    class_counts: dict[str, int] = {}
    injections = 0
    idx = 0

    for block in blocks:
        clean, flagged = scrub_injection(block["text"])
        injections += int(flagged)
        block["text"] = clean
        for chunk in chunk_block(block):
            dc = classify(chunk["text"])
            class_counts[dc] = class_counts.get(dc, 0) + 1
            cid = _cid(path.name, idx, chunk["text"])
            ids.append(cid)
            texts.append(chunk["text"])
            metas.append(
                {
                    "source": chunk["source"],
                    "page": chunk.get("page") if chunk.get("page") is not None else -1,
                    "kind": chunk.get("kind", "text"),
                    "data_class": dc,
                }
            )
            idx += 1

    if ids:
        vectordb.add(ids, texts, metas)

    # metrics rows inherit the data_class of their label text
    if metric_rows:
        for r in metric_rows:
            r["data_class"] = classify(r["label"])
        metrics_db.add_many(metric_rows)

    # understanding file: derived summary artifact (precomputed)
    understanding = {
        "source": path.name,
        "chunks": len(ids),
        "data_class_breakdown": class_counts,
        "metric_rows": len(metric_rows),
        "injections_neutralised": injections,
        "sample_labels": sorted({r["label"] for r in metric_rows})[:40],
    }
    (UNDERSTANDING_DIR / f"{path.stem}.json").write_text(
        json.dumps(understanding, indent=2)
    )
    return understanding


def main():
    print("Resetting index...")
    vectordb.reset()
    metrics_db.init()
    metrics_db.clear()

    files = [p for p in DATA_DIR.iterdir() if p.is_file()]
    if not files:
        print(f"No data files in {DATA_DIR}. Drop Apple 10-K PDFs / 10-Q Excel there.")
        return

    total = 0
    for p in files:
        info = ingest_file(p)
        if info.get("skipped"):
            print(f"  - skipped {p.name} (unsupported)")
            continue
        total += info["chunks"]
        print(
            f"  + {p.name}: {info['chunks']} chunks, "
            f"{info['metric_rows']} metrics, "
            f"{info['injections_neutralised']} injections neutralised"
        )
        print(f"      classes: {info['data_class_breakdown']}")

    print(f"\nDone. {total} chunks in Chroma ({vectordb.count()} total). "
          f"Understanding files in {UNDERSTANDING_DIR}")


if __name__ == "__main__":
    main()
