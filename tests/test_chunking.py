"""Tests for chunking strategies."""

import pytest

from chunking import (
    build_chunk_metas,
    chunk_text,
    semantic_chunks,
    sentence_aware_chunks,
)


def test_chunk_text_basic():
    chunks = chunk_text("a" * 1200, chunk_size=500, overlap=50)
    assert len(chunks) >= 2
    assert all(len(c) <= 500 for c in chunks)


def test_chunk_text_empty():
    assert chunk_text("") == []


def test_sentence_aware_packs_sentences():
    text = "Hello world. This is two. Now three. And four. End now."
    out = sentence_aware_chunks(text, chunk_size=30, overlap=10)
    assert out
    # First chunk should contain at least one sentence.
    assert "Hello world" in out[0]


def test_semantic_chunks_preserve_label():
    blocks = [("Para one. Para two.", "page-1"), ("Other section text.", "section-2")]
    out = semantic_chunks(blocks, chunk_size=200, overlap=20)
    labels = {label for _, label in out}
    assert "page-1" in labels
    assert "section-2" in labels


def test_build_chunk_metas_assigns_indices_and_pages():
    chunks = [("a", "page-3"), ("b", "section-1: Intro")]
    metas = build_chunk_metas(chunks, doc_id="doc-x")
    assert metas[0].doc_id == "doc-x"
    assert metas[0].chunk_index == 0
    assert metas[0].page_number == 3
    assert metas[1].page_number is None
    assert metas[1].section_label.startswith("section-1")


def test_zero_overlap_is_preserved():
    assert chunk_text("abcdefgh", chunk_size=4, overlap=0) == ["abcd", "efgh"]


@pytest.mark.parametrize("size,overlap", [(0, 0), (8, -1), (8, 8), (8, 10)])
def test_invalid_configuration_fails_without_looping(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("abcdefghijk", chunk_size=size, overlap=overlap)


def test_oversized_sentence_is_split_and_keeps_source_label():
    text = "x" * 71
    chunks = semantic_chunks([(text, "page-3")], chunk_size=20, overlap=0)
    assert all(len(chunk) <= 20 and label == "page-3" for chunk, label in chunks)
    assert "".join(chunk for chunk, _ in chunks) == text


def test_sentence_overlap_cannot_overfill_the_next_chunk():
    chunks = sentence_aware_chunks("Short. This fits exactly.", chunk_size=18, overlap=10)
    assert chunks == ["Short.", "This fits exactly."]
