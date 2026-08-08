"""Central configuration: paths, models, roles, and the RBAC data-class model.

Everything the rest of the system needs to agree on lives here so there is a
single source of truth for the access-control rules and model names.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"           # drop Apple 10-K PDFs + 10-Q Excel here
STORE_DIR = ROOT / "store"
CHROMA_DIR = STORE_DIR / "chroma"  # persistent vector index
UNDERSTANDING_DIR = STORE_DIR / "understanding"  # derived summaries / schema notes
METRICS_DB = STORE_DIR / "metrics.db"
FEEDBACK_DB = STORE_DIR / "feedback.db"

for _d in (DATA_DIR, CHROMA_DIR, UNDERSTANDING_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Models (all local / offline)
# --------------------------------------------------------------------------- #
EMBED_MODEL = os.getenv("AZENTIO_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Ollama runs the LLM locally. `ollama pull llama3.1:8b` before first use.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("AZENTIO_LLM_MODEL", "llama3.1:8b")

COLLECTION_NAME = "financials"
CHUNK_TOKENS = 500        # approx target chunk size (word-based heuristic)
CHUNK_OVERLAP = 60
TOP_K = 6                 # chunks retrieved per query

# --------------------------------------------------------------------------- #
# RBAC model
# --------------------------------------------------------------------------- #
# Every chunk is tagged with exactly one data_class at ingestion time. RBAC is
# then a *metadata filter on the vector query* — restricted chunks are never
# retrieved, so they cannot leak even when an answer would need to combine
# permitted + restricted sources.
DATA_CLASSES = {
    "financials_public",   # revenue, income statements, balance sheet, cash flow
    "headcount_comp",      # employees, headcount, salaries, stock-based comp, exec pay
    "strategic",           # strategy, outlook, risk factors, competition, forward-looking
    "legal_risk",          # legal proceedings, litigation, regulatory
}

# role -> set of data_classes it may access
ROLE_PERMISSIONS = {
    "CEO":     {"financials_public", "headcount_comp", "strategic", "legal_risk"},  # everything
    "CTO":     {"financials_public", "strategic", "legal_risk"},   # most — but NOT headcount/comp
    "HR":      {"financials_public", "headcount_comp"},            # people data + public financials
    "Analyst": {"financials_public"},                              # public financials only
}


def allowed_classes(role: str) -> set[str]:
    """Return the data_classes a role may access. Unknown role => nothing."""
    return ROLE_PERMISSIONS.get(role, set())
