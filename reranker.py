"""
Optional cross-encoder reranker.

If `sentence-transformers` ships a CrossEncoder we use it; otherwise the
reranker is a no-op pass-through. Importable in either case.
"""

from __future__ import annotations

from typing import Optional

from vectorstore import ChunkMeta


_CROSS_ENCODER = None
_CROSS_ENCODER_LOADED = False


def _try_load(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    global _CROSS_ENCODER, _CROSS_ENCODER_LOADED
    if _CROSS_ENCODER_LOADED:
        return _CROSS_ENCODER
    _CROSS_ENCODER_LOADED = True
    try:
        from sentence_transformers import CrossEncoder  # type: ignore
        _CROSS_ENCODER = CrossEncoder(model_name)
    except Exception:
        _CROSS_ENCODER = None
    return _CROSS_ENCODER


def is_available() -> bool:
    return _try_load() is not None


def rerank(
    query: str,
    hits: list[tuple[str, float, ChunkMeta]],
    top_k: Optional[int] = None,
) -> list[tuple[str, float, ChunkMeta]]:
    """
    Rerank retrieval hits by cross-encoder relevance.

    If the cross-encoder is unavailable (e.g. the model can't be downloaded),
    return the input untouched (truncated to top_k if provided).
    """
    if not hits:
        return []
    encoder = _try_load()
    if encoder is None:
        return hits[: top_k] if top_k else hits

    pairs = [(query, text) for text, _, _ in hits]
    try:
        scores = encoder.predict(pairs)
    except Exception:
        return hits[: top_k] if top_k else hits

    rescored = [
        (text, float(score), meta)
        for (text, _, meta), score in zip(hits, scores)
    ]
    rescored.sort(key=lambda x: x[1], reverse=True)
    return rescored[: top_k] if top_k else rescored
