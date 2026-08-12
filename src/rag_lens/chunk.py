"""Chunking: split extracted text into embed-sized pieces with overlap.

Two modes (RAG_CHUNK env var):
- window (default): fixed word windows with overlap — fast, predictable
- semantic: split on embedding similarity drops — higher quality, slower
"""

from __future__ import annotations

import os
import re

from .model import Chunk

MAX_WORDS = int(os.environ.get("RAG_CHUNK_MAX_WORDS", "400"))
OVERLAP_WORDS = int(os.environ.get("RAG_CHUNK_OVERLAP", "60"))
MODE = os.environ.get("RAG_CHUNK", "window")
SEM_THRESHOLD = float(os.environ.get("RAG_CHUNK_THRESHOLD", "0.55"))

_SENT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _window_split(text: str, max_words: int = MAX_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text] if text.strip() else []
    step = max(1, max_words - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start: start + max_words]
        if window:
            chunks.append(" ".join(window))
        if start + max_words >= len(words):
            break
    return chunks


def _cos(a: list[float], b: list[float]) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _semantic_split(text: str, max_words: int = MAX_WORDS) -> list[str]:
    sents = [s.strip() for s in _SENT.split(text) if s.strip()]
    if len(sents) <= 1:
        return [text] if text.strip() else []
    try:
        from .embed import embed
        vecs = embed(sents)
    except Exception:
        return _window_split(text, max_words=max_words)
    chunks, cur, cur_words = [], [sents[0]], len(sents[0].split())
    for i in range(1, len(sents)):
        sim = _cos(vecs[i - 1], vecs[i])
        w = len(sents[i].split())
        if sim < SEM_THRESHOLD or cur_words + w > max_words:
            chunks.append(" ".join(cur))
            cur, cur_words = [sents[i]], w
        else:
            cur.append(sents[i])
            cur_words += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_document(doc: Chunk) -> list[Chunk]:
    """Split a single document Chunk into embed-sized sub-chunks."""
    if MODE == "semantic":
        pieces = _semantic_split(doc.text)
    else:
        pieces = _window_split(doc.text)

    if len(pieces) <= 1:
        return [doc]

    result: list[Chunk] = []
    for i, piece in enumerate(pieces, start=1):
        result.append(Chunk(
            doc_id=doc.doc_id,
            chunk_id=f"{doc.chunk_id}#{i}",
            source=doc.source,
            text=piece,
            location=f"{doc.location} #{i}" if len(pieces) > 1 else doc.location,
            page=doc.page,
            extra=doc.extra,
        ))
    return result


def chunk_documents(docs: list[Chunk]) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc))
    return out
