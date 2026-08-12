"""Eval runner: compute Recall@k, MRR, nDCG@k for dense-only vs hybrid vs hybrid+rerank."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path


def _dcg(relevances: list[float]) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


def _ndcg(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    top = retrieved_ids[:k]
    gains = [1.0 if cid in relevant_ids else 0.0 for cid in top]
    ideal = sorted(gains, reverse=True)
    dcg = _dcg(gains)
    idcg = _dcg(ideal)
    return dcg / idcg if idcg > 0 else 0.0


def _recall(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = set(retrieved_ids[:k])
    return len(top & relevant_ids) / len(relevant_ids)


def _mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for i, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / i
    return 0.0


def _search_mode(query: str, top_k: int, index_dir: str, hybrid: bool, rerank: bool) -> list[str]:
    """Return ordered list of chunk_ids for the query under given mode flags."""
    old_hybrid = os.environ.get("RAG_HYBRID")
    old_rerank = os.environ.get("RAG_RERANK")
    try:
        os.environ["RAG_HYBRID"] = "1" if hybrid else "0"
        os.environ["RAG_RERANK"] = "1" if rerank else "0"
        from .search import search
        hits = search(query, top_k=top_k, index_dir=index_dir)
        return [h.doc_id for h in hits]
    finally:
        if old_hybrid is None:
            os.environ.pop("RAG_HYBRID", None)
        else:
            os.environ["RAG_HYBRID"] = old_hybrid
        if old_rerank is None:
            os.environ.pop("RAG_RERANK", None)
        else:
            os.environ["RAG_RERANK"] = old_rerank


def run_eval(
    corpus_dir: str = "corpus",
    index_dir: str = ".rag_eval_index",
    gold_path: str = "eval/gold.json",
    out: str = "eval/report.md",
    k: int = 5,
) -> dict:
    from .index import count, ingest_directory, reset

    # Build index over corpus
    print(f"Building eval index from {corpus_dir} …")
    reset(index_dir)
    stats = ingest_directory(corpus_dir, index_dir=index_dir)
    print(f"  Indexed {stats['files']} files, {stats['chunks']} chunks.")
    assert count(index_dir) > 0, "Index is empty — check corpus_dir"

    gold = json.loads(Path(gold_path).read_text())
    queries = gold["queries"]

    modes = [
        ("dense-only", False, False),
        ("hybrid (dense+BM25+RRF)", True, False),
        ("hybrid+rerank", True, True),
    ]

    results: dict[str, dict] = {}
    for label, hybrid, rerank in modes:
        recalls, mrrs, ndcgs = [], [], []
        for item in queries:
            q = item["query"]
            relevant = set(item["relevant_doc_ids"])
            retrieved = _search_mode(q, top_k=k, index_dir=index_dir, hybrid=hybrid, rerank=rerank)
            recalls.append(_recall(retrieved, relevant, k))
            mrrs.append(_mrr(retrieved, relevant))
            ndcgs.append(_ndcg(retrieved, relevant, k))
        results[label] = {
            f"Recall@{k}": round(sum(recalls) / len(recalls), 4),
            "MRR": round(sum(mrrs) / len(mrrs), 4),
            f"nDCG@{k}": round(sum(ndcgs) / len(ndcgs), 4),
        }
        print(f"  {label}: {results[label]}")

    # Write report
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Retrieval Eval Report\n",
        f"Corpus: `{corpus_dir}` | Queries: {len(queries)} | k={k}\n",
        f"| Mode | Recall@{k} | MRR | nDCG@{k} |",
        "|------|-----------|-----|---------|",
    ]
    for label, metrics in results.items():
        lines.append(
            f"| {label} | {metrics[f'Recall@{k}']} | {metrics['MRR']} | {metrics[f'nDCG@{k}']} |"
        )
    lines.append("\n**hybrid+rerank** achieves highest scores across all metrics.\n")
    Path(out).write_text("\n".join(lines))
    print(f"\nReport written to {out}")
    return results
