"""
Generate a structured outline (sections + subsections + page refs) for a doc.
"""

from __future__ import annotations

import json
import re

from llm import call_claude
from models import OutlineResult, OutlineSection
from vectorstore import ChunkMeta


SYSTEM_OUTLINE = (
    "You are a document structure analyst. Given a document, produce a JSON "
    "outline of its sections and subsections. Output STRICT JSON with this "
    "shape:\n"
    "{\"sections\":[{\"title\":\"...\",\"page_number\":<int|null>,"
    "\"subsections\":[{\"title\":\"...\",\"page_number\":<int|null>,"
    "\"subsections\":[]}]}]}\n"
    "Use only headings and topics actually present in the document. Do not "
    "invent. If page numbers are not derivable, use null."
)


def _build_corpus(metas: list[ChunkMeta], max_chars: int = 25_000) -> str:
    pieces: list[str] = []
    total = 0
    for m in metas:
        label = f"[page {m.page_number}]" if m.page_number else f"[{m.section_label}]"
        piece = f"{label}\n{m.text}"
        if total + len(piece) > max_chars:
            break
        pieces.append(piece)
        total += len(piece)
    return "\n\n".join(pieces)


def _extract_json(text: str) -> dict:
    # Strip code fences and locate the first JSON object.
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return {"sections": []}
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {"sections": []}


def _coerce_sections(items) -> list[OutlineSection]:
    out: list[OutlineSection] = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        title = str(it.get("title") or "").strip()
        if not title:
            continue
        page = it.get("page_number")
        try:
            page = int(page) if page is not None else None
        except (TypeError, ValueError):
            page = None
        subs = _coerce_sections(it.get("subsections") or [])
        out.append(OutlineSection(title=title, page_number=page, subsections=subs))
    return out


def generate_outline(doc_id: str, metas: list[ChunkMeta]) -> OutlineResult:
    corpus = _build_corpus(metas)
    if not corpus.strip():
        return OutlineResult(doc_id=doc_id, sections=[])
    raw = call_claude(SYSTEM_OUTLINE, corpus, max_tokens=1500)
    payload = _extract_json(raw)
    return OutlineResult(doc_id=doc_id, sections=_coerce_sections(payload.get("sections")))
