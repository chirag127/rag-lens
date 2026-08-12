"""Shared fixtures for rag-lens tests."""

from __future__ import annotations

from pathlib import Path

import pytest


CORPUS_MD = """\
# Information Retrieval

Information retrieval (IR) is the process of finding relevant information from a collection.

## BM25

BM25 is a probabilistic ranking function used by search engines. It scores documents based on
term frequency, inverse document frequency, and document length normalization.

## Vector Space Model

The vector space model represents documents as TF-IDF weighted vectors. Cosine similarity
measures relevance between a query vector and document vectors.

## Evaluation

Precision@k measures the fraction of top-k results that are relevant.
Recall@k measures how many relevant documents appear in top-k results.
MRR (Mean Reciprocal Rank) averages the reciprocal rank of the first relevant result.
nDCG (Normalized Discounted Cumulative Gain) measures ranking quality with position discounting.
"""

CORPUS_MD2 = """\
# Vector Databases

A vector database stores dense embedding vectors and supports approximate nearest neighbor search.

## LanceDB

LanceDB is an embedded vector database with native hybrid search combining vector (HNSW) and
full-text (BM25/tantivy) search. Reciprocal Rank Fusion (RRF) combines the ranked lists.

## HNSW

Hierarchical Navigable Small World (HNSW) builds a multi-layer graph for fast ANN search.
It achieves high recall at millisecond latency.

## Embeddings

BGE-M3 is a 1024-dimensional multilingual embedding model from BAAI.
bge-small-en-v1.5 is a 384-dimensional fast model for English tasks.
"""


@pytest.fixture()
def corpus_dir(tmp_path: Path) -> Path:
    """Two markdown files with distinct topics."""
    (tmp_path / "ir.md").write_text(CORPUS_MD)
    (tmp_path / "vdb.md").write_text(CORPUS_MD2)
    return tmp_path


@pytest.fixture()
def index_dir(tmp_path: Path) -> Path:
    return tmp_path / "idx"
