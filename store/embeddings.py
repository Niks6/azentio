"""Local embedding model (sentence-transformers). Loaded once, reused.

We compute embeddings ourselves and hand vectors to Chroma so nothing has to be
downloaded at query time — the system runs fully offline after the model is
cached on first use.
"""
from __future__ import annotations

from functools import lru_cache

from config import EMBED_MODEL


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    vecs = _model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vecs.tolist()


def embed_one(text: str) -> list[float]:
    return embed([text])[0]
