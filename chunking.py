"""
Smarter chunking utilities.

Three strategies are exposed:
  - chunk_text: simple fixed-size with overlap (kept for backwards compat with rag.py).
  - sentence_aware_chunks: tries to break only at sentence boundaries.
  - semantic_chunks: splits on headings/paragraphs first, then by size.

All chunkers preserve the (text, label) provenance produced by loaders.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from config import settings

PageBlock = tuple[str, str]
LabeledChunk = tuple[str, str]  # (text, label)


# ---------------------------------------------------------------------------
# Basic
# ---------------------------------------------------------------------------

def _chunk_options(chunk_size: int | None, overlap: int | None) -> tuple[int, int]:
    size = settings.CHUNK_SIZE if chunk_size is None else chunk_size
    if size <= 0:
        raise ValueError("chunk_size must be positive")
    step_overlap = min(settings.CHUNK_OVERLAP, size - 1) if overlap is None else overlap
    if not 0 <= step_overlap < size:
        raise ValueError("overlap must be nonnegative and smaller than chunk_size")
    return size, step_overlap


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Fixed-size overlapping chunks."""
    chunk_size, overlap = _chunk_options(chunk_size, overlap)
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


# ---------------------------------------------------------------------------
# Sentence-aware
# ---------------------------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _split_sentences(text: str) -> list[str]:
    parts = _SENT_SPLIT.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def sentence_aware_chunks(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Pack sentences greedily until chunk_size is reached."""
    chunk_size, overlap = _chunk_options(chunk_size, overlap)
    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for sent in sentences:
        if len(sent) > chunk_size:
            if buf:
                chunks.append(" ".join(buf))
                buf, buf_len = [], 0
            chunks.extend(chunk_text(sent, chunk_size, overlap))
            continue
        if buf_len + len(sent) > chunk_size and buf:
            chunks.append(" ".join(buf).strip())
            # Sentence-level overlap: keep tail sentences worth ~overlap chars.
            tail: list[str] = []
            tail_len = 0
            for s in reversed(buf):
                if tail_len + len(s) > min(overlap, chunk_size - len(sent) - 1):
                    break
                tail.insert(0, s)
                tail_len += len(s) + 1
            buf = tail
            buf_len = tail_len
        buf.append(sent)
        buf_len += len(sent) + 1
    if buf:
        chunks.append(" ".join(buf).strip())
    return chunks


# ---------------------------------------------------------------------------
# Semantic (heading/paragraph aware) over labeled blocks
# ---------------------------------------------------------------------------

_PARA_SPLIT = re.compile(r"\n\s*\n")


def semantic_chunks(
    blocks: list[PageBlock],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[LabeledChunk]:
    """
    Walk loader blocks (already heading- or page-bounded), split each into
    paragraphs, then merge into ~chunk_size pieces while preserving the
    block's label.
    """
    chunk_size, overlap = _chunk_options(chunk_size, overlap)
    out: list[LabeledChunk] = []
    for text, label in blocks:
        paragraphs = [p.strip() for p in _PARA_SPLIT.split(text) if p.strip()]
        buf: list[str] = []
        buf_len = 0
        for para in paragraphs:
            if len(para) > chunk_size:
                # Flush current buffer first
                if buf:
                    out.append((" ".join(buf), label))
                    buf, buf_len = [], 0
                # Sentence-aware split for this oversized paragraph.
                for piece in sentence_aware_chunks(para, chunk_size, overlap):
                    out.append((piece, label))
                continue
            if buf_len + len(para) > chunk_size and buf:
                out.append((" ".join(buf), label))
                buf, buf_len = [], 0
            buf.append(para)
            buf_len += len(para) + 1
        if buf:
            out.append((" ".join(buf), label))
    return out


# ---------------------------------------------------------------------------
# Build ChunkMeta sequences from labeled chunks
# ---------------------------------------------------------------------------

def _page_from_label(label: str) -> int | None:
    m = re.match(r"page-(\d+)", label or "")
    return int(m.group(1)) if m else None


def build_chunk_metas(
    chunks: Iterable[LabeledChunk], doc_id: str, start_index: int = 0
):
    """Construct ChunkMeta objects. Imported lazily so this module can be
    used (e.g. in lightweight test envs) without faiss installed."""
    from vectorstore import ChunkMeta  # local import — depends on faiss

    metas: list[ChunkMeta] = []
    for i, (text, label) in enumerate(chunks):
        metas.append(
            ChunkMeta(
                text=text,
                doc_id=doc_id,
                chunk_index=start_index + i,
                page_number=_page_from_label(label),
                section_label=label,
            )
        )
    return metas
