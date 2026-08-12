"""Unit tests for chunking."""

from __future__ import annotations

import pytest
from rag_lens.chunk import _window_split, chunk_document
from rag_lens.model import Chunk


def _chunk(text: str, doc_id: str = "d1") -> Chunk:
    return Chunk(doc_id=doc_id, chunk_id=f"{doc_id}-0", source="test.md", text=text, location="document")


def test_window_split_short_text():
    text = "Hello world"
    assert _window_split(text, max_words=100) == [text]


def test_window_split_respects_max_words():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = _window_split(text, max_words=50, overlap=10)
    assert all(len(c.split()) <= 50 for c in chunks)
    assert len(chunks) >= 4


def test_window_split_overlap_continuity():
    words = [f"w{i}" for i in range(100)]
    text = " ".join(words)
    chunks = _window_split(text, max_words=20, overlap=5)
    # Each consecutive pair shares some words
    for a, b in zip(chunks, chunks[1:]):
        a_words = set(a.split())
        b_words = set(b.split())
        assert a_words & b_words, "Adjacent chunks should share overlap words"


def test_chunk_document_single_chunk():
    c = _chunk("Short text that fits.")
    result = chunk_document(c)
    assert len(result) == 1
    assert result[0].text == "Short text that fits."
    assert result[0].chunk_id == c.chunk_id


def test_chunk_document_multi_chunk():
    text = " ".join(f"word{i}" for i in range(500))
    c = _chunk(text)
    result = chunk_document(c)
    assert len(result) > 1
    for r in result:
        assert r.doc_id == c.doc_id
        assert r.source == c.source
        assert "#" in r.chunk_id  # sub-chunk suffix


def test_chunk_document_preserves_metadata():
    c = _chunk("some text")
    c.page = 3
    result = chunk_document(c)
    assert all(r.page == 3 for r in result)
