"""Unit tests for answer synthesis (mocked network)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from rag_lens.answer import synthesize
from rag_lens.search import Hit


def _hit(doc_id: str = "d1", snippet: str = "Some text.") -> Hit:
    return Hit(
        chunk_id=f"{doc_id}-0",
        doc_id=doc_id,
        source=f"{doc_id}.md",
        location="document",
        snippet=snippet,
        score=0.9,
        page=None,
    )


def test_synthesize_no_hits():
    answer, llm_used = synthesize("query", [])
    assert llm_used is False
    assert "No relevant" in answer


def test_synthesize_llm_unavailable_degradation():
    """All providers fail → graceful fallback with retrieved passages."""
    hits = [_hit("ir", "BM25 is a ranking function."), _hit("vdb", "LanceDB is a vector DB.")]

    with patch("urllib.request.urlopen", side_effect=OSError("network down")):
        answer, llm_used = synthesize("What is BM25?", hits)

    assert llm_used is False
    assert "LLM unavailable" in answer
    assert "BM25" in answer or "ir.md" in answer


def test_synthesize_kilo_success():
    """Kilo succeeds → answer returned with llm_used=True."""
    hits = [_hit("doc1", "BM25 is a probabilistic ranking function.")]

    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({
        "choices": [{"message": {"content": "BM25 is a ranking function [1]."}}]
    }).encode()
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = MagicMock(return_value=False)

    with patch("urllib.request.urlopen", return_value=mock_resp):
        answer, llm_used = synthesize("What is BM25?", hits)

    assert llm_used is True
    assert "BM25" in answer


def test_synthesize_kilo_fails_pollinations_succeeds():
    """Kilo fails → fallback to pollinations."""
    hits = [_hit("doc1", "RAG combines retrieval with generation.")]

    poll_resp = MagicMock()
    poll_resp.read.return_value = json.dumps({
        "choices": [{"message": {"content": "RAG stands for Retrieval Augmented Generation [1]."}}]
    }).encode()
    poll_resp.__enter__ = lambda s: s
    poll_resp.__exit__ = MagicMock(return_value=False)

    call_count = 0

    def fake_urlopen(req, timeout=30):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise OSError("kilo down")
        return poll_resp

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        answer, llm_used = synthesize("What is RAG?", hits)

    assert llm_used is True
    assert call_count == 2


def test_synthesize_context_includes_citations():
    """Context sent to LLM includes [1], [2] citation markers."""
    hits = [_hit("a", "Snippet A."), _hit("b", "Snippet B.")]
    captured_body = {}

    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({
        "choices": [{"message": {"content": "Answer [1]."}}]
    }).encode()
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = MagicMock(return_value=False)

    def fake_urlopen(req, timeout=30):
        import json as _json
        body = _json.loads(req.data)
        captured_body.update(body)
        return mock_resp

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        synthesize("query", hits)

    user_msg = captured_body["messages"][1]["content"]
    assert "[1]" in user_msg
    assert "[2]" in user_msg
