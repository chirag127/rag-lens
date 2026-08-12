"""FastAPI service — POST /search, POST /answer, GET /health."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .index import DEFAULT_INDEX_DIR, count
from .search import Hit, search
from .telemetry import span

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("rag_lens.api")

INDEX_DIR = os.environ.get("RAG_INDEX_DIR", DEFAULT_INDEX_DIR)

app = FastAPI(
    title="rag-lens",
    description="Hybrid RAG service: dense + BM25 + RRF + cross-encoder rerank.",
    version="1.0.0",
)


# ── Schemas ──────────────────────────────────────────────────────────────────

class HitOut(BaseModel):
    chunk_id: str
    doc_id: str
    source: str
    location: str
    citation: str
    snippet: str
    score: float
    page: int | None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResponse(BaseModel):
    query: str
    hits: list[HitOut]
    latency_ms: float


class AnswerRequest(BaseModel):
    query: str
    top_k: int = 5


class AnswerResponse(BaseModel):
    query: str
    answer: str
    llm_used: bool
    hits: list[HitOut]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    index_chunks: int
    index_dir: str


# ── Helpers ───────────────────────────────────────────────────────────────────

def _hit_out(h: Hit) -> HitOut:
    return HitOut(
        chunk_id=h.chunk_id,
        doc_id=h.doc_id,
        source=h.source,
        location=h.location,
        citation=h.citation(),
        snippet=h.snippet,
        score=round(h.score, 6),
        page=h.page,
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    n = count(INDEX_DIR)
    return HealthResponse(status="ok", index_chunks=n, index_dir=INDEX_DIR)


@app.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query must be non-empty")
    t0 = time.perf_counter()
    with span("search", query=req.query, top_k=req.top_k):
        hits = search(req.query, top_k=req.top_k, index_dir=INDEX_DIR)
    ms = (time.perf_counter() - t0) * 1000
    log.info("search query=%r hits=%d latency_ms=%.1f", req.query, len(hits), ms)
    return SearchResponse(
        query=req.query,
        hits=[_hit_out(h) for h in hits],
        latency_ms=round(ms, 2),
    )


@app.post("/answer", response_model=AnswerResponse)
def answer_endpoint(req: AnswerRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query must be non-empty")
    t0 = time.perf_counter()
    with span("answer", query=req.query, top_k=req.top_k):
        with span("retrieve"):
            hits = search(req.query, top_k=req.top_k, index_dir=INDEX_DIR)
        with span("synthesize"):
            from .answer import synthesize
            answer_text, llm_used = synthesize(req.query, hits)
    ms = (time.perf_counter() - t0) * 1000
    log.info(
        "answer query=%r llm_used=%s hits=%d latency_ms=%.1f",
        req.query, llm_used, len(hits), ms,
    )
    return AnswerResponse(
        query=req.query,
        answer=answer_text,
        llm_used=llm_used,
        hits=[_hit_out(h) for h in hits],
        latency_ms=round(ms, 2),
    )
