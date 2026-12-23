"""
Document summarization in three styles: short, detailed, executive.

Uses a map-reduce strategy for long docs:
  1. Group chunks into roughly token-bounded windows.
  2. Summarize each window into intermediate notes.
  3. Combine the notes into a final summary in the requested style.
"""

from __future__ import annotations

from collections.abc import Iterable

from llm import call_claude
from models import SummaryResult
from vectorstore import ChunkMeta

SYSTEM_SHORT = (
    "You are a precise summarization assistant. Produce a single concise "
    "paragraph (max 5 sentences) capturing the document's core message. "
    "No headings, no bullet points."
)

SYSTEM_DETAILED = (
    "You are a structured summarization assistant. Produce 5-7 bullet "
    "points covering the document's key topics, findings, and supporting "
    "evidence. Each bullet should be one sentence."
)

SYSTEM_EXECUTIVE = (
    "You are an executive briefing assistant. Produce: \n"
    "1) A one-line TL;DR.\n"
    "2) 'Key Points:' followed by 4-6 bullets.\n"
    "3) 'Risks / Open Questions:' followed by 2-4 bullets.\n"
    "Be terse, decision-oriented, and surface anything that looks like "
    "uncertainty, ambiguity, or risk."
)

SYSTEM_MAP = (
    "You are a notetaking assistant. Read the document fragment and write "
    "5-10 short factual notes preserving names, numbers, and conclusions. "
    "Output as a bulleted list. Do not invent facts."
)


def _windows(metas: Iterable[ChunkMeta], max_chars: int = 12_000) -> list[str]:
    """Pack chunks into ~max_chars windows for the map step."""
    out: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for m in metas:
        piece = m.text or ""
        if buf_len + len(piece) > max_chars and buf:
            out.append("\n\n".join(buf))
            buf, buf_len = [], 0
        buf.append(piece)
        buf_len += len(piece)
    if buf:
        out.append("\n\n".join(buf))
    return out


def _map_phase(metas: list[ChunkMeta]) -> str:
    windows = _windows(metas)
    if not windows:
        return ""
    if len(windows) == 1:
        return windows[0]
    notes: list[str] = []
    for i, w in enumerate(windows, start=1):
        partial = call_claude(
            SYSTEM_MAP,
            f"Document fragment {i}/{len(windows)}:\n\n{w}",
            max_tokens=600,
        )
        notes.append(partial)
    return "\n\n".join(notes)


def _parse_bullets(text: str) -> list[str]:
    bullets: list[str] = []
    for line in (text or "").splitlines():
        s = line.strip().lstrip("-*•").strip()
        if s:
            bullets.append(s)
    return bullets


def _summarize(doc_id: str, metas: list[ChunkMeta], style: str) -> SummaryResult:
    body = _map_phase(metas)
    if not body.strip():
        return SummaryResult(doc_id=doc_id, style=style, summary="(empty document)")
    style = style.lower()
    if style == "short":
        text = call_claude(SYSTEM_SHORT, body, max_tokens=400)
        return SummaryResult(doc_id=doc_id, style=style, summary=text.strip())
    if style == "detailed":
        text = call_claude(SYSTEM_DETAILED, body, max_tokens=800)
        return SummaryResult(
            doc_id=doc_id,
            style=style,
            summary=text.strip(),
            bullets=_parse_bullets(text),
        )
    if style == "executive":
        text = call_claude(SYSTEM_EXECUTIVE, body, max_tokens=900)
        # Try to split risks out of the response.
        lower = text.lower()
        risks: list[str] = []
        if "risk" in lower:
            split_at = lower.find("risk")
            risks_block = text[split_at:]
            risks = _parse_bullets(risks_block)
        return SummaryResult(
            doc_id=doc_id,
            style=style,
            summary=text.strip(),
            bullets=_parse_bullets(text),
            risks=risks,
        )
    raise ValueError(f"Unknown summary style: {style!r}")


def summarize_short(doc_id: str, metas: list[ChunkMeta]) -> SummaryResult:
    return _summarize(doc_id, metas, "short")


def summarize_detailed(doc_id: str, metas: list[ChunkMeta]) -> SummaryResult:
    return _summarize(doc_id, metas, "detailed")


def summarize_executive(doc_id: str, metas: list[ChunkMeta]) -> SummaryResult:
    return _summarize(doc_id, metas, "executive")


def summarize(doc_id: str, metas: list[ChunkMeta], style: str) -> SummaryResult:
    return _summarize(doc_id, metas, style)
