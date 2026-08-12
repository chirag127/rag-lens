"""Tests for the FastAPI endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag_lens.index import add_chunks, reset
from rag_lens.model import Chunk


@pytest.fixture(autouse=True)
def _patch_index_dir(tmp_path, monkeypatch):
    idx = str(tmp_path / "test_idx")
    monkeypatch.setenv("RAG_INDEX_DIR", idx)
    # Reload api module so INDEX_DIR picks up the env var
    import importlib
    import rag_lens.api as api_mod
    importlib.reload(api_mod)
    yield idx
    reset(idx)


@pytest.fixture()
def client(_patch_index_dir):
    from rag_lens.api import app
    return TestClient(app)


@pytest.fixture()
def populated_index(_patch_index_dir):
    chunks = [
        Chunk(doc_id="ir", chunk_id="ir-0", source="ir.md", text="BM25 probabilistic ranking function for information retrieval.", location="doc"),
        Chunk(doc_id="vdb", chunk_id="vdb-0", source="vdb.md", text="LanceDB embedded vector database hybrid search RRF fusion.", location="doc"),
        Chunk(doc_id="rag", chunk_id="rag-0", source="rag.md", text="RAG retrieval augmented generation pipeline with cross-encoder rerank.", location="doc"),
    ]
    add_chunks(chunks, index_dir=_patch_index_dir)
    return _patch_index_dir


def test_health_empty(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["index_chunks"] == 0


def test_health_populated(client, populated_index):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["index_chunks"] == 3


def test_search_returns_hits(client, populated_index):
    r = client.post("/search", json={"query": "BM25 ranking", "top_k": 2})
    assert r.status_code == 200
    data = r.json()
    assert data["query"] == "BM25 ranking"
    assert len(data["hits"]) > 0
    assert data["latency_ms"] > 0
    hit = data["hits"][0]
    assert "chunk_id" in hit
    assert "citation" in hit
    assert "@" in hit["citation"]


def test_search_empty_query(client, populated_index):
    r = client.post("/search", json={"query": "", "top_k": 3})
    assert r.status_code == 400


def test_search_empty_index_returns_empty(client):
    r = client.post("/search", json={"query": "anything", "top_k": 3})
    assert r.status_code == 200
    assert r.json()["hits"] == []


def test_answer_returns_structure(client, populated_index):
    r = client.post("/answer", json={"query": "What is RAG?", "top_k": 3})
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data
    assert isinstance(data["llm_used"], bool)
    assert len(data["answer"]) > 0
    # hits are always populated (retrieval always runs)
    assert len(data["hits"]) > 0


def test_answer_empty_query(client):
    r = client.post("/answer", json={"query": "  "})
    assert r.status_code == 400
