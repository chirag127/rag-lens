"""LanceDB index — embedded hybrid store (vector + full-text/BM25).

Schema: chunk_id, doc_id, source, location, page, text, vector.
Full-text index on `text` enables lexical/BM25 search.
Vector column enables dense ANN search.
search.py fuses both via RRF.
"""

from __future__ import annotations

from pathlib import Path

from .chunk import chunk_documents
from .embed import embed, dim
from .extract import extract
from .model import Chunk

DEFAULT_INDEX_DIR = ".rag_index"
TABLE = "rag_lens"


def _db(index_dir: str | Path):
    import lancedb
    return lancedb.connect(str(index_dir))


def _table_names(db) -> list[str]:
    try:
        result = db.list_tables()
        # lancedb >= 0.25: list_tables() returns ListTablesResponse with .tables
        if hasattr(result, "tables"):
            return result.tables or []
        # older: returns list directly
        return list(result)
    except Exception:
        try:
            return db.table_names()  # type: ignore[attr-defined]
        except Exception:
            return []


def _table(index_dir: str | Path):
    db = _db(index_dir)
    if TABLE in _table_names(db):
        return db.open_table(TABLE)
    return None


def _row(chunk: Chunk, vec: list[float]) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "source": chunk.source,
        "location": chunk.location,
        "page": chunk.page or 0,
        "text": chunk.text,
        "vector": vec,
    }


def add_chunks(chunks: list[Chunk], index_dir: str | Path = DEFAULT_INDEX_DIR) -> int:
    """Embed and store chunks; (re)build FTS index."""
    if not chunks:
        return 0
    vecs = embed([c.text for c in chunks])
    rows = [_row(c, v) for c, v in zip(chunks, vecs)]
    db = _db(index_dir)
    if TABLE in _table_names(db):
        tbl = db.open_table(TABLE)
        tbl.add(rows)
    else:
        tbl = db.create_table(TABLE, data=rows)
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tbl.create_fts_index("text", replace=True)  # type: ignore[attr-defined]
    except Exception:
        pass
    return len(chunks)


def ingest_file(path: str | Path, index_dir: str | Path = DEFAULT_INDEX_DIR) -> int:
    """Extract → chunk → index a single file. Returns chunk count added."""
    docs = extract(path)
    if not docs:
        return 0
    chunks = chunk_documents(docs)
    return add_chunks(chunks, index_dir)


def ingest_directory(
    directory: str | Path,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    on_progress=None,
) -> dict:
    """Walk directory, ingest all supported files."""
    from .model import kind_for_ext
    root = Path(directory)
    stats = {"files": 0, "chunks": 0, "errors": []}
    candidates = sorted(root.rglob("*")) if root.is_dir() else [root]
    for p in candidates:
        if not p.is_file():
            continue
        if kind_for_ext(p.suffix) is None:
            continue
        try:
            n = ingest_file(p, index_dir)
            stats["files"] += 1
            stats["chunks"] += n
            if on_progress:
                on_progress(str(p), n)
        except Exception as e:
            stats["errors"].append(f"{p}: {e}")
    return stats


def count(index_dir: str | Path = DEFAULT_INDEX_DIR) -> int:
    t = _table(index_dir)
    return t.count_rows() if t is not None else 0


def reset(index_dir: str | Path = DEFAULT_INDEX_DIR) -> None:
    db = _db(index_dir)
    if TABLE in _table_names(db):
        db.drop_table(TABLE)
