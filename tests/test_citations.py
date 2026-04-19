"""Tests for citation building and formatting."""

from citations import build_citations, format_answer_with_citations
from vectorstore import ChunkMeta


def _hits():
    return [
        (
            "Aivar Innovations builds enterprise AI accelerators.",
            0.92,
            ChunkMeta(
                text="Aivar Innovations builds enterprise AI accelerators.",
                doc_id="doc-1",
                chunk_index=0,
                page_number=1,
                section_label="page-1",
            ),
        ),
        (
            "Convogent is conversational AI.",
            0.81,
            ChunkMeta(
                text="Convogent is conversational AI.",
                doc_id="doc-1",
                chunk_index=1,
                page_number=2,
                section_label="page-2",
            ),
        ),
    ]


def test_build_citations_uses_filename_lookup():
    citations = build_citations(_hits(), filename_lookup={"doc-1": "white-paper.pdf"})
    assert len(citations) == 2
    assert citations[0].doc_filename == "white-paper.pdf"
    assert citations[0].page_number == 1
    assert 0 < citations[0].similarity <= 1
    # Excerpt should be a string with non-zero length.
    assert citations[0].excerpt


def test_format_answer_appends_sources():
    citations = build_citations(_hits(), filename_lookup={"doc-1": "wp.pdf"})
    text = format_answer_with_citations("This is the answer.", citations)
    assert "Sources:" in text
    assert "[1]" in text
    assert "[2]" in text
    assert "wp.pdf" in text


def test_format_answer_with_no_citations_unchanged():
    assert format_answer_with_citations("hi", []) == "hi"
