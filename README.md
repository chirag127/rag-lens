# rag-lens

> Production hybrid-RAG service — LanceDB vector store · BGE embeddings · BM25 full-text · RRF fusion · cross-encoder reranking · FastAPI · OpenTelemetry.

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/chirag127/rag-lens?style=social)](https://github.com/chirag127/rag-lens/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/chirag127/rag-lens)](https://github.com/chirag127/rag-lens/commits)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg?logo=python&logoColor=white)](https://python.org)

## What it is / why it exists

Dense-only retrieval misses exact-match queries; BM25-only misses paraphrases. **rag-lens** runs both, fuses them with Reciprocal Rank Fusion, and rescores the top candidates with a cross-encoder — a hybrid pipeline that measurably beats either half alone. It runs **fully local on CPU** (embeddings + reranking via `sentence-transformers`, no API key), ships a FastAPI service with `/search` and `/answer`, and includes a reproducible retrieval-eval harness so you can prove the quality gains on your own corpus.

- **Repo**: <https://github.com/chirag127/rag-lens>
- **Landing (GH Pages)**: <https://chirag127.github.io/rag-lens/>
- **No hosted demo** — self-host via Docker or the CLI (see below).

⭐ If this is useful, please **star the repo** — it helps others find it.

## Architecture

```mermaid
graph TD
    A[Documents<br/>md/txt/pdf] -->|extract + chunk| B[Chunks + metadata]
    B -->|embed BGE| C[LanceDB<br/>vector index]
    B -->|tantivy| D[LanceDB<br/>FTS/BM25 index]

    Q[User query] -->|embed| E[Dense retrieval<br/>HNSW ANN]
    Q -->|tokenize| F[BM25 retrieval<br/>full-text]

    C --> E
    D --> F

    E -->|ranked list A| G[RRF Fusion]
    F -->|ranked list B| G

    G -->|top-40 candidates| H[Cross-encoder<br/>rerank]
    H -->|top-5 hits| I[FastAPI /search]
    H --> J[LLM synthesis<br/>keyless]
    J -->|answer + citations| K[FastAPI /answer]

    style G fill:#e8f4fd,stroke:#4a90d9
    style H fill:#e8f4fd,stroke:#4a90d9
```

## Features

- **Hybrid retrieval** — dense (HNSW via LanceDB) + sparse (BM25/tantivy), combined with **RRF** so no score calibration is needed.
- **Cross-encoder reranking** — `cross-encoder/ms-marco-MiniLM-L-6-v2` rescores the top-40; degrades gracefully if the model is unavailable.
- **Fully local inference** — embeddings + reranking run on CPU via `sentence-transformers`, **no API key**.
- **Answer synthesis** — keyless LLM writes cited answers; falls back to a chunk dump when offline.
- **OpenTelemetry** — spans around embed/search/rerank/answer; console exporter by default, OTLP via env.
- **Reproducible eval** — Recall@k, MRR, nDCG@k across three retrieval modes; auto-generated report.
- **PDF/MD/TXT ingestion** via PyMuPDF.

## Eval results

Evaluated on 10 queries over a 5-document public-domain corpus (IR, NLP, RAG, vector DBs, infra):

| Mode | Recall@5 | MRR | nDCG@5 |
|------|----------|-----|--------|
| dense-only | 1.0 | 1.0 | 0.9539 |
| hybrid (dense+BM25+RRF) | 1.0 | 1.0 | 0.9569 |
| **hybrid + rerank** | **1.0** | **1.0** | **0.9817** |

hybrid+rerank achieves the highest nDCG@5 (+2.8 pts over dense-only). Reproduce with `rag-lens eval`.

## Tech stack

- **Python 3.11+**
- **LanceDB** (vector + full-text index) · **tantivy** (BM25)
- **sentence-transformers** — BGE embeddings + MS-MARCO cross-encoder
- **PyMuPDF** (PDF extraction)
- **FastAPI** + **Uvicorn**
- **httpx** (keyless LLM synthesis) · **pydantic**
- **OpenTelemetry SDK** + OTLP gRPC exporter
- **pytest** / **pytest-asyncio** / **reportlab** (tests + eval fixtures)

## Repo structure

```text
rag-lens/
├── src/rag_lens/
│   ├── extract.py      # md/txt/pdf → text
│   ├── chunk.py        # window / semantic chunking
│   ├── embed.py        # BGE sentence-transformers
│   ├── index.py        # LanceDB vector + FTS index, ingest
│   ├── search.py       # dense + BM25 + RRF fusion
│   ├── rerank.py       # cross-encoder rescoring
│   ├── answer.py       # keyless LLM synthesis + citations
│   ├── api.py          # FastAPI: /search /answer /health
│   ├── eval_runner.py  # Recall@k / MRR / nDCG@k
│   ├── telemetry.py    # OpenTelemetry spans
│   └── __main__.py     # CLI: ingest / search / eval / serve
├── corpus/             # sample public-domain corpus
├── eval/               # gold.json + run_eval.py
├── Dockerfile          # multi-stage; uvicorn on :8000
├── docker-compose.yml  # service + persistent index volume
└── pyproject.toml
```

## Quick start

Requires Python `>=3.11`.

```bash
# Install
pip install -e ".[dev]"

# Index a corpus
rag-lens ingest corpus/

# Hybrid search
rag-lens search "What is BM25 and how does it work?"

# Serve the API (http://localhost:8000/docs)
rag-lens serve

# Reproduce the eval
rag-lens eval --corpus corpus/ --gold eval/gold.json
```

### Docker

```bash
docker compose up            # builds image, mounts a persistent index volume
# POST http://localhost:8000/search
# POST http://localhost:8000/answer
# GET  http://localhost:8000/health
```

The Docker image is multi-stage (Python 3.11-slim), runs Uvicorn on port **8000**, and persists the index to `/data/index`.

## API reference

### `POST /search`
```json
{ "query": "What is RRF fusion?", "top_k": 5 }
```
Returns ranked hits with `chunk_id`, `source`, `location`, `snippet`, `score`, `citation`.

### `POST /answer`
```json
{ "query": "Explain cross-encoder reranking", "top_k": 5 }
```
Returns `answer` (LLM-synthesized, cited), `llm_used`, and `hits`. Degrades to a chunk dump if the LLM is offline.

### `GET /health`
Returns `{ "status": "ok", "index_chunks": N, "index_dir": "..." }`.

## CLI reference

| Command | What it does |
|---|---|
| `rag-lens ingest <dir>` | Extract, chunk, embed, and index a directory of documents |
| `rag-lens search "<query>"` | Hybrid search (`--top-k N`, `--index <dir>`) |
| `rag-lens eval` | Run retrieval eval (`--corpus`, `--gold`, `--out`) |
| `rag-lens serve` | Start the FastAPI server (`--host`, `--port`) |

## Configuration

| Env var | Default | Purpose |
|---------|---------|---------|
| `RAG_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model (any sentence-transformers model) |
| `RAG_RERANKER` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder rerank model |
| `RAG_HYBRID` | `1` | `0` = dense-only |
| `RAG_RERANK` | `1` | `0` = skip reranking |
| `RAG_CANDIDATES` | `40` | Candidate pool size before rerank |
| `RAG_INDEX_DIR` | `.rag_index` | LanceDB index path |
| `RAG_CHUNK` | `window` | `window` or `semantic` chunking |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | _(console)_ | OTLP collector endpoint |

## Deploy

**Fly.io** (free tier):
```bash
fly launch --name rag-lens --dockerfile Dockerfile
fly volumes create rag_index --size 1
fly deploy
```

**Render**: connect the repo, set `Dockerfile` as the build target, mount `/data/index`.

## Cost

**$0 to self-host.** All inference (embeddings + reranking) runs locally on CPU with no API key; answer synthesis uses a keyless LLM. Runs on any free-tier container host.

## Part of the oriz family

One of ~80 projects in the **oriz** family. See the blog at <https://blog.oriz.in>.

## Contributing

Issues and PRs welcome. Conventional commits, `main` only. Keep `pytest` green.

## License

MIT © Chirag Singhal — see [LICENSE](LICENSE).

## Author

Chirag Singhal · <chirag@oriz.in>

## Status

**Stable** (v1.0.0) — hybrid retrieval, reranking, API, and eval harness are complete and benchmarked. Self-host via Docker or CLI.

_Conventional commits are the changelog._
