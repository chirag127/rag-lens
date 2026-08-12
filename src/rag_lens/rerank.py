"""Cross-encoder reranker (local, sentence-transformers).

Default: cross-encoder/ms-marco-MiniLM-L-6-v2 (fast, English, MS MARCO trained).
Override with RAG_RERANKER env var.
Lazy-loaded; callers degrade gracefully if unavailable.
"""

from __future__ import annotations

import os

_MODEL_NAME = os.environ.get("RAG_RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2")
_ce = None
_failed = False


def _get():
    global _ce, _failed
    if _ce is not None or _failed:
        return _ce
    try:
        from sentence_transformers import CrossEncoder
        _ce = CrossEncoder(_MODEL_NAME, max_length=512)
    except Exception:
        _failed = True
    return _ce


def rerank(query: str, docs: list[str]) -> list[float] | None:
    """Score each (query, doc) pair. Higher = more relevant. None if unavailable."""
    ce = _get()
    if ce is None or not docs:
        return None
    try:
        scores = ce.predict([(query, d) for d in docs])
        return [float(s) for s in scores]
    except Exception:
        return None
