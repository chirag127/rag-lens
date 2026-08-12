"""Integration tests for ingest + search pipeline."""

from __future__ import annotations

import os

import pytest
from rag_lens.index import add_chunks, count, ingest_directory, reset
from rag_lens.model import Chunk
from rag_lens.search import Hit, search


def _make_chunk(doc_id: str, text: str, n: int = 0) -> Chunk:
    return Chunk(
        doc_id=doc_id,
        chunk_id=f"{doc_id}-{n}",
        source=f"{doc_id}.md",
        text=text,
        location=f"chunk {n}",
    )


def test_empty_index_returns_no_hits(tmp_path):
    hits = search("anything", index_dir=tmp_path / "empty_idx")
    assert hits == []


def test_add_and_search_basic(tmp_path):
    idx = tmp_path / "idx"
    chunks = [
        _make_chunk("ir", "BM25 is a probabilistic ranking function used by search engines.", 0),
        _make_chunk("vdb", "LanceDB is an embedded vector database with hybrid search support.", 1),
        _make_chunk("rag", "Retrieval-Augmented Generation combines retrieval with language models.", 2),
    ]
    added = add_chunks(chunks, index_dir=idx)
    assert added == 3
    assert count(idx) == 3

    hits = search("probabilistic ranking function BM25", top_k=1, index_dir=idx)
    assert len(hits) == 1
    assert hits[0].doc_id == "ir"
    assert "BM25" in hits[0].snippet


def test_search_citation_format(tmp_path):
    idx = tmp_path / "idx"
    c = _make_chunk("doc1", "Information retrieval evaluation using recall and precision.", 0)
    add_chunks([c], index_dir=idx)
    hits = search("recall precision", top_k=1, index_dir=idx)
    assert hits
    assert "@" in hits[0].citation()
    assert hits[0].source == "doc1.md"


def test_search_returns_top_k(tmp_path):
    idx = tmp_path / "idx"
    chunks = [_make_chunk(f"doc{i}", f"document number {i} with unique content item {i}", i) for i in range(10)]
    add_chunks(chunks, index_dir=idx)
    hits = search("document content", top_k=3, index_dir=idx)
    assert len(hits) <= 3


def test_ingest_directory(corpus_dir, index_dir):
    stats = ingest_directory(corpus_dir, index_dir=index_dir)
    assert stats["files"] == 2
    assert stats["chunks"] >= 2
    assert not stats["errors"]
    assert count(index_dir) >= 2


def test_hybrid_search_finds_keyword_match(corpus_dir, index_dir):
    ingest_directory(corpus_dir, index_dir=index_dir)
    # "BM25" appears verbatim in ir.md — hybrid BM25 should surface it
    hits = search("BM25 probabilistic ranking", top_k=3, index_dir=index_dir)
    assert hits
    texts = " ".join(h.snippet for h in hits).lower()
    assert "bm25" in texts or "ranking" in texts


def test_vector_search_finds_semantic_match(corpus_dir, index_dir):
    os.environ["RAG_HYBRID"] = "0"
    try:
        ingest_directory(corpus_dir, index_dir=index_dir)
        # Semantic query without exact keyword overlap
        hits = search("approximate nearest neighbor graph traversal", top_k=3, index_dir=index_dir)
        assert hits
    finally:
        os.environ.pop("RAG_HYBRID", None)


def test_rerank_doesnt_crash(corpus_dir, index_dir):
    ingest_directory(corpus_dir, index_dir=index_dir)
    hits = search("vector database embedding", top_k=3, index_dir=index_dir)
    # Rerank runs by default; just ensure no exception and scores are floats
    assert all(isinstance(h.score, float) for h in hits)


def test_reset_clears_index(tmp_path):
    idx = tmp_path / "idx"
    add_chunks([_make_chunk("d", "some text", 0)], index_dir=idx)
    assert count(idx) == 1
    reset(idx)
    assert count(idx) == 0
