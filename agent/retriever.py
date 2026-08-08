"""Retrieval: RBAC-filtered vector search + BM25 keyword rerank + feedback penalties.

Hybrid retrieval matters for financial queries: embeddings capture meaning
("profitability trend") while BM25 nails exact terms ("R&D expense FY2023").
Down-voted chunks are demoted using penalties from the feedback store.
"""
from __future__ import annotations

from rank_bm25 import BM25Okapi

from config import TOP_K
from store import feedback_db, metrics_db, vectordb


def _bm25_scores(query: str, docs: list[str]) -> list[float]:
    if not docs:
        return []
    tokenized = [d.lower().split() for d in docs]
    bm = BM25Okapi(tokenized)
    return list(bm.get_scores(query.lower().split()))


def retrieve(query: str, allowed: set[str], k: int = TOP_K) -> list[dict]:
    # over-fetch from the vector index (already RBAC-filtered), then rerank
    candidates = vectordb.query(query, allowed=allowed, k=k * 3)
    if not candidates:
        return []

    docs = [c["text"] for c in candidates]
    bm = _bm25_scores(query, docs)
    bm_max = max(bm) or 1.0
    penalties = feedback_db.chunk_penalties()

    for i, c in enumerate(candidates):
        vec = 1.0 - c["distance"]           # cosine distance -> similarity
        kw = bm[i] / bm_max                 # normalized keyword score
        pen = penalties.get(c["id"], 0.0)   # feedback demotion
        c["score"] = 0.65 * vec + 0.35 * kw - pen

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:k]


def lookup_metrics(query: str, allowed: set[str]) -> list[dict]:
    """Best-effort exact-number path. Pulls candidate metric rows by keyword."""
    terms = [w for w in query.replace("?", "").split() if len(w) > 3]
    seen, out = set(), []
    for t in terms:
        for row in metrics_db.lookup(t, allowed=allowed, limit=15):
            key = (row["label"], row["period"], row["source"])
            if key not in seen:
                seen.add(key)
                out.append(row)
    return out[:25]
