"""Hybrid search: dense (vector) + sparse (BM25) → RRF fusion → cross-encoder rerank.

Pipeline:
  1. Embed query (BGE)
  2. Dense ANN search → top CANDIDATES
  3. BM25 full-text search → top CANDIDATES  (if hybrid mode)
  4. RRF fusion of dense + BM25 ranked lists
  5. Cross-encoder rerank fused candidates → final top_k

Environment:
  RAG_HYBRID=0  — disable hybrid (vector-only)
  RAG_RERANK=0  — disable cross-encoder rerank
  RAG_CANDIDATES=40 — candidate pool size before rerank
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .embed import embed
from .index import DEFAULT_INDEX_DIR, _table

CANDIDATES = int(os.environ.get("RAG_CANDIDATES", "40"))
RRF_K = int(os.environ.get("RAG_RRF_K", "60"))


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    source: str
    location: str
    snippet: str
    score: float
    page: int | None

    def citation(self) -> str:
        return f"{Path(self.source).name} @ {self.location}"


def _make_hit(row: dict, score: float) -> Hit:
    txt = row.get("text", "")
    return Hit(
        chunk_id=row.get("chunk_id", ""),
        doc_id=row.get("doc_id", ""),
        source=row.get("source", ""),
        location=row.get("location", ""),
        snippet=(txt[:300] + "…") if len(txt) > 300 else txt,
        score=float(score),
        page=row.get("page") or None,
    )


def _rrf_fuse(lists: list[list[dict]], score_key: str = "_rrf_score") -> list[dict]:
    """Reciprocal Rank Fusion over multiple ranked lists of row dicts."""
    scores: dict[str, float] = {}
    rows_by_id: dict[str, dict] = {}
    for ranked in lists:
        for rank, row in enumerate(ranked, start=1):
            cid = row.get("chunk_id", str(rank))
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            rows_by_id[cid] = row
    fused = sorted(rows_by_id.values(), key=lambda r: scores[r.get("chunk_id", "")], reverse=True)
    for row in fused:
        cid = row.get("chunk_id", "")
        row["_rrf_score"] = scores.get(cid, 0.0)
    return fused


def search(
    query: str,
    top_k: int = 5,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
) -> list[Hit]:
    tbl = _table(index_dir)
    if tbl is None or tbl.count_rows() == 0:
        return []

    hybrid = os.environ.get("RAG_HYBRID", "1") != "0"
    do_rerank = os.environ.get("RAG_RERANK", "1") != "0"
    cand_n = max(top_k, CANDIDATES)

    qvec = embed([query])[0]

    # Dense retrieval
    dense_rows = tbl.search(qvec).limit(cand_n).to_list()

    if hybrid:
        # BM25 full-text retrieval
        try:
            fts_rows = tbl.search(query, query_type="fts").limit(cand_n).to_list()
        except Exception:
            fts_rows = []

        if fts_rows:
            candidates = _rrf_fuse([dense_rows, fts_rows])
        else:
            candidates = dense_rows
            for i, r in enumerate(candidates, start=1):
                r["_rrf_score"] = 1.0 / (RRF_K + i)
    else:
        candidates = dense_rows
        for i, r in enumerate(candidates, start=1):
            r["_rrf_score"] = 1.0 / (RRF_K + i)

    candidates = candidates[:cand_n]

    # Cross-encoder rerank
    if do_rerank and candidates:
        try:
            from .rerank import rerank
            scores = rerank(query, [r.get("text", "") for r in candidates])
            if scores is not None:
                for r, s in zip(candidates, scores):
                    r["_final_score"] = s
                candidates.sort(key=lambda r: r["_final_score"], reverse=True)
            else:
                for r in candidates:
                    r["_final_score"] = r.get("_rrf_score", 0.0)
        except Exception:
            for r in candidates:
                r["_final_score"] = r.get("_rrf_score", 0.0)
    else:
        for r in candidates:
            r["_final_score"] = r.get("_rrf_score", 0.0)

    return [_make_hit(r, r["_final_score"]) for r in candidates[:top_k]]
