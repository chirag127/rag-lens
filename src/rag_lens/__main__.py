"""CLI: rag-lens ingest / search / eval / serve."""

from __future__ import annotations

import argparse
import sys


def _cmd_ingest(args) -> int:
    from .index import DEFAULT_INDEX_DIR, count, ingest_directory

    idx = args.index or DEFAULT_INDEX_DIR

    def prog(path, n):
        print(f"  {path} -> {n} chunks")

    print(f"Ingesting {args.directory} into {idx} …")
    stats = ingest_directory(args.directory, index_dir=idx, on_progress=prog)
    total = count(idx)
    print(
        f"\nDone. files={stats['files']} chunks_added={stats['chunks']} "
        f"total_in_index={total}"
    )
    for e in stats["errors"]:
        print(f"  ERROR {e}", file=sys.stderr)
    return 0


def _cmd_search(args) -> int:
    from .index import DEFAULT_INDEX_DIR
    from .search import search

    idx = args.index or DEFAULT_INDEX_DIR
    hits = search(args.query, top_k=args.top_k, index_dir=idx)
    if not hits:
        print("No results. Run `rag-lens ingest <dir>` first.")
        return 1
    for i, h in enumerate(hits, start=1):
        print(f"\n#{i}  score={h.score:.4f}  {h.citation()}")
        print(f"    {h.snippet[:200]}")
    return 0


def _cmd_eval(args) -> int:
    from .eval_runner import run_eval

    idx = args.index or ".rag_eval_index"
    run_eval(corpus_dir=args.corpus, index_dir=idx, gold_path=args.gold, out=args.out)
    return 0


def _cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run(
        "rag_lens.api:app",
        host=args.host,
        port=args.port,
        reload=False,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag-lens", description="Hybrid RAG service.")
    p.add_argument("--index", default=None, help="index directory")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="index a directory of documents")
    pi.add_argument("directory", help="path to corpus directory")
    pi.set_defaults(func=_cmd_ingest)

    ps = sub.add_parser("search", help="hybrid search the index")
    ps.add_argument("query")
    ps.add_argument("--top-k", type=int, default=5)
    ps.set_defaults(func=_cmd_search)

    pe = sub.add_parser("eval", help="run retrieval evaluation")
    pe.add_argument("--corpus", default="corpus", help="corpus directory to index")
    pe.add_argument("--gold", default="eval/gold.json", help="gold standard file")
    pe.add_argument("--out", default="eval/report.md", help="output report path")
    pe.set_defaults(func=_cmd_eval)

    pserve = sub.add_parser("serve", help="start FastAPI server")
    pserve.add_argument("--host", default="0.0.0.0")
    pserve.add_argument("--port", type=int, default=8000)
    pserve.set_defaults(func=_cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
