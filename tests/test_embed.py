"""Unit tests for embedding."""

from __future__ import annotations

import math

import pytest
from rag_lens.embed import dim, embed


def test_embed_returns_correct_count():
    texts = ["hello world", "foo bar baz"]
    vecs = embed(texts)
    assert len(vecs) == 2


def test_embed_returns_correct_dim():
    vecs = embed(["test sentence"])
    assert len(vecs[0]) == dim()


def test_embed_normalized():
    vecs = embed(["normalize me"])
    v = vecs[0]
    norm = math.sqrt(sum(x * x for x in v))
    assert abs(norm - 1.0) < 1e-4


def test_embed_empty_list():
    assert embed([]) == []


def test_embed_similar_texts_are_closer():
    vecs = embed([
        "information retrieval using BM25",
        "BM25 is a ranking function for search",
        "machine learning for image classification",
    ])

    def cos(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb)

    sim_related = cos(vecs[0], vecs[1])
    sim_unrelated = cos(vecs[0], vecs[2])
    assert sim_related > sim_unrelated
