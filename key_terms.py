"""
Extract domain-important terms from a document, with definitions inferred
from in-document context.
"""

from __future__ import annotations

import json
import re

from llm import call_claude
from models import KeyTerm, KeyTermsResult
from vectorstore import ChunkMeta


SYSTEM_KEY_TERMS = (
    "You are a glossary builder. Read the document and extract 8-15 key "
    "terms that are central to understanding it. For each term, write a "
    "1-2 sentence definition based ONLY on context found in the document. "
    "Do NOT use outside knowledge. If a term has a likely page reference, "
    "include it. Output STRICT JSON:\n"
    "{\"terms\":[{\"term\":\"...\",\"definition\":\"...\","
    "\"page_hint\":<int|null>}]}"
)


def _corpus(metas: list[ChunkMeta], cap: int = 18_000) -> str:
    parts: list[str] = []
    total = 0
    for m in metas:
        label = f"[page {m.page_number}]" if m.page_number else ""
        piece = (label + "\n" + m.text).strip()
        if total + len(piece) > cap:
            break
        parts.append(piece)
        total += len(piece)
    return "\n\n".join(parts)


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}


def extract_key_terms(doc_id: str, metas: list[ChunkMeta]) -> KeyTermsResult:
    corpus = _corpus(metas)
    if not corpus.strip():
        return KeyTermsResult(doc_id=doc_id, terms=[])
    raw = call_claude(SYSTEM_KEY_TERMS, corpus, max_tokens=1500)
    data = _extract_json(raw)
    terms: list[KeyTerm] = []
    for item in data.get("terms") or []:
        if not isinstance(item, dict):
            continue
        term = str(item.get("term") or "").strip()
        definition = str(item.get("definition") or "").strip()
        if not term or not definition:
            continue
        page = item.get("page_hint")
        try:
            page = int(page) if page is not None else None
        except (TypeError, ValueError):
            page = None
        terms.append(KeyTerm(term=term, definition=definition, page_hint=page))
    return KeyTermsResult(doc_id=doc_id, terms=terms)
