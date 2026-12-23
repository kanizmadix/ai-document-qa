"""
Embedding logic using sentence-transformers.
Model: all-MiniLM-L6-v2
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# Load model once at module level to avoid repeated loading
_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """Lazy-load and cache the embedding model."""
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed a list of text strings into dense vectors.

    Args:
        texts: List of strings to embed.

    Returns:
        numpy array of shape (len(texts), embedding_dim) with float32 values.
    """
    model = get_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string into a dense vector.

    Args:
        query: The query string.

    Returns:
        numpy array of shape (1, embedding_dim) with float32 values.
    """
    return embed_texts([query])
