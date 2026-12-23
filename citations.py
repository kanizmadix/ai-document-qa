"""
Citation tracking utilities.

After retrieval, build typed Citation objects from chunks + scores + metadata,
and format final answer text with inline source markers like [1], [2].
"""

from __future__ import annotations

from collections.abc import Iterable

from models import Citation
from storage import get_document
from vectorstore import ChunkMeta


def _excerpt(text: str, max_len: int = 220) -> str:
    text = (text or "").strip().replace("\n", " ")
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


def build_citations(
    hits: Iterable[tuple[str, float, ChunkMeta]],
    filename_lookup: dict[str, str] | None = None,
) -> list[Citation]:
    """Convert retrieval hits into Citation models."""
    filename_lookup = dict(filename_lookup or {})
    citations: list[Citation] = []
    for text, score, meta in hits:
        fn = filename_lookup.get(meta.doc_id)
        if not fn:
            doc = get_document(meta.doc_id)
            fn = doc.filename if doc else meta.doc_id
            filename_lookup[meta.doc_id] = fn
        citations.append(
            Citation(
                excerpt=_excerpt(text),
                page_number=meta.page_number,
                section_label=meta.section_label,
                doc_id=meta.doc_id,
                doc_filename=fn,
                similarity=round(float(score), 4),
                chunk_index=meta.chunk_index,
            )
        )
    return citations


def evidence_context(
    hits: list[tuple[str, float, ChunkMeta]], citations: list[Citation]
) -> str:
    """Keep citation previews short while sending complete, numbered passages."""
    parts = []
    for i, ((text, _, _), citation) in enumerate(zip(hits, citations, strict=True), 1):
        location = citation.doc_filename
        if citation.page_number:
            location += f" p.{citation.page_number}"
        parts.append(f"[{i}] ({location})\n{text}")
    return "\n\n".join(parts)


def format_answer_with_citations(answer: str, citations: list[Citation]) -> str:
    """Append a Sources block with numbered references to the answer."""
    if not citations:
        return answer
    lines = ["", "Sources:"]
    for i, c in enumerate(citations, start=1):
        loc_parts = [c.doc_filename]
        if c.page_number:
            loc_parts.append(f"p.{c.page_number}")
        elif c.section_label:
            loc_parts.append(c.section_label)
        loc = " — ".join(loc_parts)
        lines.append(f"[{i}] {loc} (sim={c.similarity:.2f}): {c.excerpt}")
    return f"{answer}\n" + "\n".join(lines)
