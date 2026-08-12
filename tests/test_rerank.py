"""Unit tests for cross-encoder reranker."""

from __future__ import annotations

import pytest

from rag_lens.rerank import rerank


def test_rerank_empty_docs():
    scores = rerank("query", [])
    assert scores is None


def test_rerank_returns_scores():
    scores = rerank("what is BM25", ["BM25 is a ranking function", "neural networks for vision"])
    if scores is None:
        pytest.skip("reranker model unavailable")
    assert len(scores) == 2
    assert all(isinstance(s, float) for s in scores)


def test_rerank_relevant_scores_higher():
    scores = rerank(
        "BM25 ranking function",
        [
            "BM25 is a probabilistic ranking function used in information retrieval.",
            "Convolutional neural networks excel at image classification tasks.",
        ],
    )
    if scores is None:
        pytest.skip("reranker model unavailable")
    assert scores[0] > scores[1], "Relevant doc should score higher than irrelevant"
