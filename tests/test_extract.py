"""Unit tests for text extraction."""

from __future__ import annotations

from pathlib import Path

import pytest
from rag_lens.extract import extract


def test_extract_markdown(tmp_path: Path):
    f = tmp_path / "test.md"
    f.write_text("# Title\n\nSome content here.")
    chunks = extract(f)
    assert len(chunks) == 1
    assert "Title" in chunks[0].text
    assert chunks[0].location == "document"
    assert chunks[0].source == str(f)
    assert chunks[0].doc_id == "test"  # stem


def test_extract_txt(tmp_path: Path):
    f = tmp_path / "notes.txt"
    f.write_text("Plain text content.")
    chunks = extract(f)
    assert len(chunks) == 1
    assert chunks[0].doc_id == "notes"


def test_extract_empty_file(tmp_path: Path):
    f = tmp_path / "empty.md"
    f.write_text("")
    chunks = extract(f)
    assert chunks == []


def test_extract_unsupported_ext(tmp_path: Path):
    f = tmp_path / "data.csv"
    f.write_text("col1,col2")
    chunks = extract(f)
    assert chunks == []


def test_extract_pdf(tmp_path: Path):
    """Test PDF extraction with a minimal PDF created via reportlab."""
    pytest.importorskip("reportlab")
    from reportlab.pdfgen import canvas

    pdf_path = tmp_path / "test.pdf"
    c = canvas.Canvas(str(pdf_path))
    c.drawString(100, 750, "Page one content about information retrieval.")
    c.showPage()
    c.drawString(100, 750, "Page two content about vector databases.")
    c.showPage()
    c.save()

    chunks = extract(pdf_path)
    assert len(chunks) == 2
    assert chunks[0].location == "page 1"
    assert chunks[1].location == "page 2"
    assert "Page one" in chunks[0].text
    assert "Page two" in chunks[1].text
