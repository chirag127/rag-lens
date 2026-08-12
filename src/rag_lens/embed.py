"""Embeddings via sentence-transformers (local, no API key).

Default: BAAI/bge-small-en-v1.5 (384-dim, fast on CPU).
Override with RAG_EMBED_MODEL env var.
For higher quality use BAAI/bge-m3 (1024-dim, multilingual).
"""

from __future__ import annotations

import os

_MODEL_NAME = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def dim() -> int:
    """Embedding dimension for current model."""
    name = _MODEL_NAME.lower()
    if "bge-m3" in name:
        return 1024
    if "large" in name or "3-large" in name:
        return 3072
    # bge-small, all-minilm, etc.
    return 384


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts. Returns list of float vectors."""
    if not texts:
        return []
    model = _get_model()
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [v.tolist() for v in vecs]
