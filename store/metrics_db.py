"""Structured metrics table (SQLite).

Exact numbers pulled from Excel go here so questions like "net income in Q3
2024" can be answered by a deterministic lookup instead of RAG — near-100%
accuracy on hard figures. Every row also carries a data_class so the same RBAC
rules apply to numeric lookups.
"""
from __future__ import annotations

import sqlite3

from config import METRICS_DB


def _conn():
    c = sqlite3.connect(METRICS_DB)
    c.row_factory = sqlite3.Row
    return c


def init():
    with _conn() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS metrics (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   source TEXT, sheet TEXT, label TEXT, period TEXT,
                   value REAL, data_class TEXT)"""
        )
        c.execute("CREATE INDEX IF NOT EXISTS idx_label ON metrics(label)")


def clear():
    with _conn() as c:
        c.execute("DELETE FROM metrics")


def add_many(rows: list[dict]):
    with _conn() as c:
        c.executemany(
            """INSERT INTO metrics (source, sheet, label, period, value, data_class)
               VALUES (:source, :sheet, :label, :period, :value, :data_class)""",
            rows,
        )


def lookup(term: str, allowed: set[str], limit: int = 25) -> list[dict]:
    """Fuzzy label search, filtered to allowed data_classes."""
    if not allowed:
        return []
    placeholders = ",".join("?" for _ in allowed)
    with _conn() as c:
        rows = c.execute(
            f"""SELECT label, period, value, source, data_class
                FROM metrics
                WHERE label LIKE ? AND data_class IN ({placeholders})
                LIMIT ?""",
            [f"%{term}%", *allowed, limit],
        ).fetchall()
    return [dict(r) for r in rows]
