"""Tests for the loaders module (txt, md, html paths only — no big deps)."""

import pytest

from exceptions import UnsupportedFormat
from loaders import load_document, supported_extensions


def test_supported_extensions_includes_core():
    exts = set(supported_extensions())
    assert ".pdf" in exts
    assert ".txt" in exts
    assert ".md" in exts
    assert ".html" in exts
    assert ".docx" in exts


def test_load_txt_returns_one_block(sample_text):
    blocks = load_document("note.txt", sample_text.encode("utf-8"))
    assert len(blocks) == 1
    assert "Aivar" in blocks[0][0]
    assert blocks[0][1].startswith("text")


def test_load_md_splits_on_headings(sample_md):
    blocks = load_document("note.md", sample_md.encode("utf-8"))
    assert len(blocks) >= 2
    # At least one block label should reference a section.
    assert any("section-" in b[1] for b in blocks)


def test_load_html_extracts_text():
    html = b"<html><body><h1>Hi</h1><p>Hello world.</p></body></html>"
    blocks = load_document("page.html", html)
    assert blocks
    text = " ".join(b[0] for b in blocks)
    assert "Hello world" in text


def test_unsupported_format_raises():
    with pytest.raises(UnsupportedFormat):
        load_document("file.xyz", b"data")


def test_empty_text_returns_empty():
    assert load_document("empty.txt", b"") == []


def test_pdf_roundtrip_preserves_page_numbers():
    import pymupdf

    with pymupdf.open() as doc:
        for label in ("alpha", "beta"):
            doc.new_page().insert_text((72, 72), label)
        raw = doc.tobytes()
    blocks = load_document("note.pdf", raw)
    assert [(s.strip(), label) for s, label in blocks] == [("alpha", "page-1"), ("beta", "page-2")]
