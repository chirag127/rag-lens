"""Live integration test for /answer LLM synthesis.

Skipped if network is offline (tests kilo.ai reachability).
Run with: pytest tests/test_answer_live.py -v -s
"""

from __future__ import annotations

import socket
import pytest

from rag_lens.answer import synthesize
from rag_lens.model import Chunk
from rag_lens.search import Hit


def _is_online() -> bool:
    try:
        socket.create_connection(("api.kilo.ai", 443), timeout=5).close()
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _is_online(), reason="network offline — skipping live LLM test")
def test_answer_live_kilo():
    """Live test: kilo.ai answers a RAG query with retrieved context."""
    hits = [
        Hit(
            chunk_id="ir-0",
            doc_id="information_retrieval",
            source="information_retrieval.md",
            location="document",
            snippet=(
                "BM25 is a probabilistic ranking function. It scores documents based on "
                "term frequency, inverse document frequency, and document length normalization. "
                "The k1 parameter controls term saturation and b controls length normalization."
            ),
            score=0.85,
            page=None,
        )
    ]
    answer, llm_used = synthesize("What is BM25 and what do the k1 and b parameters control?", hits)
    print(f"\n[live answer] llm_used={llm_used}\n{answer}\n")
    assert len(answer) > 20
    # If network is up, LLM should be used
    assert llm_used, f"Expected LLM, got degraded answer:\n{answer}"
    # Answer should reference BM25 or the parameters
    lower = answer.lower()
    assert "bm25" in lower or "k1" in lower or "term" in lower
