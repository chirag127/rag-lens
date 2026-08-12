"""Text extraction from supported file types (markdown/txt/PDF)."""

from __future__ import annotations

from pathlib import Path

from .model import Chunk, kind_for_ext


def _doc_id(path: Path) -> str:
    """Stable doc_id based on filename stem (portable across machines)."""
    return path.stem


def extract(path: str | Path) -> list[Chunk]:
    p = Path(path)
    kind = kind_for_ext(p.suffix)
    if kind == "text":
        return _extract_text(p)
    if kind == "pdf":
        return _extract_pdf(p)
    return []


def _extract_text(path: Path) -> list[Chunk]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    doc_id = _doc_id(path)
    return [Chunk(
        doc_id=doc_id,
        chunk_id=f"{doc_id}-0",
        source=str(path),
        text=text,
        location="document",
    )]


def _extract_pdf(path: Path) -> list[Chunk]:
    import pymupdf  # fitz
    doc_id = _doc_id(path)
    chunks: list[Chunk] = []
    with pymupdf.open(str(path)) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:
                chunks.append(Chunk(
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}-p{i}",
                    source=str(path),
                    text=text,
                    location=f"page {i}",
                    page=i,
                ))
    return chunks
