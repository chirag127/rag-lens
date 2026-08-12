# rag-lens

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://python.org)

**Production hybrid RAG service** — LanceDB vector store · BGE embeddings · BM25 full-text · RRF fusion · cross-encoder reranking · FastAPI · OpenTelemetry.

Live: [https://github.com/chirag127/rag-lens](https://github.com/chirag127/rag-lens)

## Quickstart

```bash
# Install
pip install -e ".[dev]"

# Index corpus
rag-lens ingest corpus/

# Search
rag-lens search "What is BM25 and how does it work?"

# Serve API (http://localhost:8000/docs)
rag-lens serve

# Run eval
rag-lens eval --corpus corpus/ --gold eval/gold.json
```

## Docker

```bash
docker compose up
# POST http://localhost:8000/search
# POST http://localhost:8000/answer
# GET  http://localhost:8000/health
```

Deploy to Fly.io or Render free tier — see [deploy notes](#deploy).

## Architecture

```mermaid
graph TD
    A[Documents<br/>md/txt/pdf] -->|extract| B[Chunks + metadata]
    B -->|embed BGE| C[LanceDB<br/>vector index]
    B -->|tantivy| D[LanceDB<br/>FTS/BM25 index]

    Q[User query] -->|embed| E[Dense retrieval<br/>HNSW ANN]
    Q -->|tokenize| F[BM25 retrieval<br/>full-text]

    C --> E
    D --> F

    E -->|ranked list A| G[RRF Fusion]
    F -->|ranked list B| G

    G -->|top-40 candidates| H[Cross-encoder<br/>Rerank]
    H -->|top-5 hits| I[FastAPI /search]
    H --> J[LLM Synthesis<br/>kilo.ai / pollinations]
    J -->|answer + citations| K[FastAPI /answer]

    style G fill:#e8f4fd
    style H fill:#e8f4fd
```

## Eval Results

Evaluated on 10 queries over a 5-document public-domain corpus (IR, NLP, RAG, vector DB, infra).

| Mode | Recall@5 | MRR | nDCG@5 |
|------|----------|-----|--------|
| dense-only | 1.0 | 1.0 | 0.9539 |
| hybrid (dense+BM25+RRF) | 1.0 | 1.0 | 0.9569 |
| **hybrid+rerank** | **1.0** | **1.0** | **0.9817** |

hybrid+rerank achieves the highest nDCG@5 (+2.8 pts over dense-only).
Run `rag-lens eval` to reproduce.

## API

### `POST /search`
```json
{ "query": "What is RRF fusion?", "top_k": 5 }
```
Returns ranked hits with `chunk_id`, `source`, `location`, `snippet`, `score`, `citation`.

### `POST /answer`
```json
{ "query": "Explain cross-encoder reranking", "top_k": 5 }
```
Returns `answer` (LLM-synthesized, cited), `llm_used`, and `hits`. Degrades to chunk dump if LLM offline.

### `GET /health`
Returns `{ "status": "ok", "index_chunks": N, "index_dir": "..." }`.

## Key engineering features

- **Hybrid retrieval**: dense (HNSW via LanceDB) + sparse (BM25/tantivy) combined with RRF — no score calibration needed
- **Cross-encoder reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2` rescores top-40 candidates; degrades gracefully if model unavailable
- **Fully local inference**: embeddings + reranking run on CPU via `sentence-transformers` — no API key required
- **OpenTelemetry**: spans around embed/search/rerank/answer; console exporter default, OTLP via `OTEL_EXPORTER_OTLP_ENDPOINT`
- **Retrieval eval**: Recall@k, MRR, nDCG@k across three retrieval modes; `eval/report.md` auto-generated

## Configuration

| Env var | Default | Description |
|---------|---------|-------------|
| `RAG_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model (any sentence-transformers model) |
| `RAG_RERANKER` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model |
| `RAG_HYBRID` | `1` | `0` = dense-only |
| `RAG_RERANK` | `1` | `0` = skip reranking |
| `RAG_CANDIDATES` | `40` | Candidate pool before rerank |
| `RAG_INDEX_DIR` | `.rag_index` | LanceDB index path |
| `RAG_CHUNK` | `window` | `window` or `semantic` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | _(console)_ | OTLP collector endpoint |

## Deploy

**Fly.io** (free tier):
```bash
fly launch --name rag-lens --dockerfile Dockerfile
fly volumes create rag_index --size 1
fly deploy
```

**Render**: connect repo, set `Dockerfile` as build target, mount `/data/index`.

## License

MIT © 2026 Chirag Singhal
