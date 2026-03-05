"""
FAISS vector store wrapper.
Stores embeddings and original text chunks in memory per session.
"""

import faiss
import numpy as np


class VectorStore:
    """
    In-memory FAISS index paired with the original text chunks.
    Each instance corresponds to one session / one uploaded document.
    """

    def __init__(self, embedding_dim: int = 384):
        """
        Initialize an empty FAISS flat L2 index.

        Args:
            embedding_dim: Dimensionality of the embedding vectors.
                           all-MiniLM-L6-v2 produces 384-dim vectors.
        """
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.chunks: list[str] = []

    def add(self, embeddings: np.ndarray, chunks: list[str]) -> None:
        """
        Add embeddings and their corresponding text chunks to the store.

        Args:
            embeddings: Float32 array of shape (n, embedding_dim).
            chunks: List of n text strings matching the embeddings.
        """
        if embeddings.shape[0] == 0:
            return
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[str]:
        """
        Retrieve the top-k most similar chunks for a query embedding.

        Args:
            query_embedding: Float32 array of shape (1, embedding_dim).
            top_k: Number of results to return.

        Returns:
            List of up to top_k text chunks, ordered by similarity.
        """
        if self.index.ntotal == 0:
            return []

        k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, k)

        results = []
        for idx in indices[0]:
            if idx != -1 and idx < len(self.chunks):
                results.append(self.chunks[idx])
        return results

    @property
    def total_chunks(self) -> int:
        """Return the number of chunks currently stored."""
        return self.index.ntotal
