"""ChromaDB wrapper. The RBAC filter lives here — the one place a query touches
the vector index — so access control cannot be bypassed by the UI or the prompt.
"""
from __future__ import annotations

from functools import lru_cache

import chromadb

from config import CHROMA_DIR, COLLECTION_NAME
from store.embeddings import embed, embed_one


@lru_cache(maxsize=1)
def _collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # embeddings are supplied manually, so no default embedding function needed
    return client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def reset():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    _collection.cache_clear()


def add(ids: list[str], texts: list[str], metadatas: list[dict]):
    _collection().add(
        ids=ids, documents=texts, metadatas=metadatas, embeddings=embed(texts)
    )


def query(text: str, allowed: set[str], k: int, exclude_ids: set[str] | None = None):
    """Vector search restricted to the caller's allowed data_classes.

    `allowed` is the set from config.allowed_classes(role). Passing an empty set
    returns nothing (deny-by-default).
    """
    if not allowed:
        return []

    where = {"data_class": {"$in": list(allowed)}}
    res = _collection().query(
        query_embeddings=[embed_one(text)],
        n_results=k + (len(exclude_ids) if exclude_ids else 0),
        where=where,
    )
    out = []
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    for i, cid in enumerate(ids):
        if exclude_ids and cid in exclude_ids:
            continue
        out.append(
            {"id": cid, "text": docs[i], "meta": metas[i], "distance": dists[i]}
        )
    return out[:k]


def count() -> int:
    return _collection().count()
