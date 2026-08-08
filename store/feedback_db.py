"""Feedback store (SQLite) — the learning loop.

Two ways feedback changes future behaviour:
  1. Corrections become few-shot examples: when a new query is similar to a
     past corrected one, the correction is injected into the prompt.
  2. Down-voted chunks accrue a penalty, pushing them down in future ranking.
Both are read back by agent/retriever.py, so a thumbs-down actually alters the
next answer.
"""
from __future__ import annotations

import json
import sqlite3
import time

from config import FEEDBACK_DB
from store.embeddings import embed_one

# cosine similarity via dot product (embeddings are normalized)
def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _conn():
    c = sqlite3.connect(FEEDBACK_DB)
    c.row_factory = sqlite3.Row
    return c


def init():
    with _conn() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS feedback (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   ts REAL, role TEXT, query TEXT, answer TEXT,
                   vote INTEGER,           -- +1 up, -1 down, 0 none
                   correction TEXT,        -- user-preferred answer, optional
                   chunk_ids TEXT,         -- json list of chunk ids used
                   q_embed TEXT)"""       # json list, for similarity recall
        )


def record(role, query, answer, vote=0, correction="", chunk_ids=None):
    with _conn() as c:
        c.execute(
            """INSERT INTO feedback (ts, role, query, answer, vote, correction,
                                     chunk_ids, q_embed)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                time.time(), role, query, answer, vote, correction or "",
                json.dumps(chunk_ids or []),
                json.dumps(embed_one(query)),
            ),
        )


def similar_corrections(query: str, threshold: float = 0.75, limit: int = 3) -> list[dict]:
    """Return past corrections whose query is semantically close to this one."""
    qe = embed_one(query)
    hits = []
    with _conn() as c:
        rows = c.execute(
            "SELECT query, correction, q_embed FROM feedback "
            "WHERE correction != '' AND vote <= 0"
        ).fetchall()
    for r in rows:
        try:
            sim = _cos(qe, json.loads(r["q_embed"]))
        except Exception:
            continue
        if sim >= threshold:
            hits.append({"query": r["query"], "correction": r["correction"], "sim": sim})
    hits.sort(key=lambda h: h["sim"], reverse=True)
    return hits[:limit]


def chunk_penalties() -> dict[str, float]:
    """Map chunk_id -> penalty (higher = more down-votes)."""
    pen: dict[str, float] = {}
    with _conn() as c:
        rows = c.execute(
            "SELECT chunk_ids, vote FROM feedback WHERE vote = -1"
        ).fetchall()
    for r in rows:
        for cid in json.loads(r["chunk_ids"] or "[]"):
            pen[cid] = pen.get(cid, 0.0) + 0.15
    return pen
