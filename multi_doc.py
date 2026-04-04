"""
Multi-document Q&A.

Each document in a session has its own VectorStore (one FAISS index). At
query time we retrieve top-K from each store, merge by similarity score,
then ask Claude with the merged context. Citations span multiple docs.
"""

from __future__ import annotations

from typing import Iterable

from citations import build_citations, format_answer_with_citations
from config import settings
from embeddings import embed_query
from llm import call_claude
from memory import get_recent_turns, render_for_prompt
from models import AskWithCitations
from storage import get_document
from vectorstore import ChunkMeta, VectorStore


SYSTEM_MULTI = (
    "You answer strictly from the provided multi-document context. "
    "When making a claim, reference sources using their numeric tag like "
    "[1], [2]. If the answer is not in the context, say "
    "'I don't have enough information in the documents to answer this.'"
)


def _gather_hits(
    stores: dict[str, VectorStore], query: str, top_k: int
) -> list[tuple[str, float, ChunkMeta]]:
    q_emb = embed_query(query)
    merged: list[tuple[str, float, ChunkMeta]] = []
    for store in stores.values():
        merged.extend(store.search_with_scores(q_emb, top_k=top_k))
    # Sort highest similarity first.
    merged.sort(key=lambda x: x[1], reverse=True)
    return merged[: top_k * 2]


def ask_across_docs(
    session_id: str,
    question: str,
    stores: dict[str, VectorStore],
    top_k: int | None = None,
    use_memory: bool = True,
) -> AskWithCitations:
    """
    Answer a question by retrieving across all FAISS indexes belonging to
    `stores` (mapping doc_id -> VectorStore).
    """
    top_k = top_k or settings.TOP_K
    if not stores:
        return AskWithCitations(
            answer="No documents in this session.",
            citations=[],
            session_id=session_id,
        )

    hits = _gather_hits(stores, question, top_k)
    if not hits:
        return AskWithCitations(
            answer="I don't have enough information in the documents to answer this.",
            citations=[],
            session_id=session_id,
        )

    # Build filename lookup from DB so citations include actual filenames.
    filename_lookup: dict[str, str] = {}
    for doc_id in stores.keys():
        doc = get_document(doc_id)
        if doc:
            filename_lookup[doc_id] = doc.filename

    citations = build_citations(hits, filename_lookup=filename_lookup)

    # Build context with [n] tags lined up with the citations.
    ctx_parts: list[str] = []
    for i, c in enumerate(citations, start=1):
        loc = c.doc_filename
        if c.page_number:
            loc += f" p.{c.page_number}"
        ctx_parts.append(f"[{i}] ({loc})\n{c.excerpt}")
    context = "\n\n".join(ctx_parts)

    history_block = ""
    if use_memory:
        history_block = render_for_prompt(get_recent_turns(session_id, n=5))

    user_message = (
        f"{history_block}"
        f"Context from documents:\n\n{context}\n\n"
        f"Question: {question}"
    )
    answer_text = call_claude(SYSTEM_MULTI, user_message, max_tokens=1024)
    answer_text = answer_text.strip() or "I don't have enough information in the documents to answer this."

    return AskWithCitations(
        answer=answer_text,
        citations=citations,
        session_id=session_id,
    )
