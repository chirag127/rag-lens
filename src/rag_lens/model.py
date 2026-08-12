"""Shared data model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

TEXT_EXTS = {".txt", ".md", ".markdown", ".rst"}
PDF_EXTS = {".pdf"}


def kind_for_ext(ext: str) -> str | None:
    ext = ext.lower()
    if ext in PDF_EXTS:
        return "pdf"
    if ext in TEXT_EXTS:
        return "text"
    return None


@dataclass
class Chunk:
    """One embed-sized piece of text with citation metadata."""

    doc_id: str        # stable identifier for the source document
    chunk_id: str      # unique within the corpus
    source: str        # human-readable source name (filename)
    text: str
    location: str      # "page 3", "chunk 2", etc.
    page: int | None = None
    extra: dict = field(default_factory=dict)

    def citation(self) -> str:
        return f"{Path(self.source).name} @ {self.location}"

    def metadata(self) -> dict:
        m: dict = {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "source": self.source,
            "location": self.location,
        }
        if self.page is not None:
            m["page"] = self.page
        return m
