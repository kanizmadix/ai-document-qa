"""
Compare two documents: themes, contradictions, unique points, side-by-side.
"""

from __future__ import annotations

import json
import re

from llm import call_claude
from models import ComparisonResult
from vectorstore import ChunkMeta


SYSTEM_COMPARE = (
    "You are a document comparison analyst. You will receive Document A and "
    "Document B. Compare them and respond with STRICT JSON of shape:\n"
    "{\"overlapping_themes\":[\"...\"],\"contradictions\":[\"...\"],"
    "\"unique_to_a\":[\"...\"],\"unique_to_b\":[\"...\"],"
    "\"side_by_side\":\"...\"}\n"
    "Each list should hold short, factual bullet strings. The "
    "'side_by_side' field should be a 1-2 paragraph executive comparison."
)


def _flatten(metas: list[ChunkMeta], cap: int) -> str:
    text_parts: list[str] = []
    total = 0
    for m in metas:
        if total >= cap:
            break
        text_parts.append(m.text)
        total += len(m.text)
    return "\n\n".join(text_parts)[:cap]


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


def compare_documents(
    doc_a_id: str,
    doc_b_id: str,
    metas_a: list[ChunkMeta],
    metas_b: list[ChunkMeta],
) -> ComparisonResult:
    a_text = _flatten(metas_a, 12_000)
    b_text = _flatten(metas_b, 12_000)
    user_message = (
        f"Document A (id={doc_a_id}):\n{a_text}\n\n"
        f"Document B (id={doc_b_id}):\n{b_text}"
    )
    raw = call_claude(SYSTEM_COMPARE, user_message, max_tokens=1500)
    data = _extract_json(raw)

    def _list(k: str) -> list[str]:
        v = data.get(k) or []
        return [str(x).strip() for x in v if str(x).strip()]

    return ComparisonResult(
        doc_a_id=doc_a_id,
        doc_b_id=doc_b_id,
        overlapping_themes=_list("overlapping_themes"),
        contradictions=_list("contradictions"),
        unique_to_a=_list("unique_to_a"),
        unique_to_b=_list("unique_to_b"),
        side_by_side=str(data.get("side_by_side") or "").strip(),
    )
