"""
FAISS vector store wrapper.

Stores embeddings, original chunk text, and per-chunk metadata
(page number, doc id, chunk index, optional section label).

Supports persistence to disk so sessions survive restarts.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, asdict
from typing import Optional

import faiss
import numpy as np


@dataclass
class ChunkMeta:
    text: str
    doc_id: str
    chunk_index: int
    page_number: Optional[int] = None
    section_label: Optional[str] = None


class VectorStore:
    """In-memory FAISS index paired with rich chunk metadata."""

    def __init__(self, embedding_dim: int = 384):
        """
        Initialize an empty FAISS flat L2 index.

        Args:
            embedding_dim: Dimensionality of the embedding vectors.
                           all-MiniLM-L6-v2 produces 384-dim vectors.
        """
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatL2(embedding_dim)
        # Parallel arrays
        self.chunks: list[str] = []
        self.metas: list[ChunkMeta] = []

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add(self, embeddings: np.ndarray, chunks: list[str]) -> None:
        """Backwards-compatible: add chunks without rich metadata."""
        if embeddings.shape[0] == 0:
            return
        self.index.add(embeddings)
        for c in chunks:
            self.chunks.append(c)
            self.metas.append(
                ChunkMeta(text=c, doc_id="default", chunk_index=len(self.metas))
            )

    def add_with_metadata(
        self,
        embeddings: np.ndarray,
        metas: list[ChunkMeta],
    ) -> None:
        """Add embeddings with per-chunk metadata."""
        if embeddings.shape[0] == 0:
            return
        assert embeddings.shape[0] == len(metas), "embeddings/metas length mismatch"
        self.index.add(embeddings)
        for m in metas:
            self.chunks.append(m.text)
            self.metas.append(m)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[str]:
        """Return list of chunk texts (backwards compatible)."""
        return [r[0] for r in self.search_with_scores(query_embedding, top_k=top_k)]

    def search_with_scores(
        self, query_embedding: np.ndarray, top_k: int = 3
    ) -> list[tuple[str, float, ChunkMeta]]:
        if self.index.ntotal == 0:
            return []
        k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, k)
        out: list[tuple[str, float, ChunkMeta]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1 or idx >= len(self.chunks):
                continue
            # Convert L2 distance to a [0,1]-ish similarity score.
            similarity = float(1.0 / (1.0 + dist))
            out.append((self.chunks[idx], similarity, self.metas[idx]))
        return out

    def get_chunks_with_metadata(self) -> list[ChunkMeta]:
        return list(self.metas)

    @property
    def total_chunks(self) -> int:
        return self.index.ntotal

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def persist(self, path: str) -> None:
        """Persist the FAISS index and metadata to a directory."""
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        meta_payload = {
            "embedding_dim": self.embedding_dim,
            "metas": [asdict(m) for m in self.metas],
        }
        with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        meta_file = os.path.join(path, "meta.json")
        index_file = os.path.join(path, "index.faiss")
        if not (os.path.isfile(meta_file) and os.path.isfile(index_file)):
            raise FileNotFoundError(f"No persisted store at {path}")
        with open(meta_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        store = cls(embedding_dim=int(payload.get("embedding_dim", 384)))
        store.index = faiss.read_index(index_file)
        store.metas = [ChunkMeta(**m) for m in payload.get("metas", [])]
        store.chunks = [m.text for m in store.metas]
        return store

    @staticmethod
    def delete_session(path: str) -> bool:
        """Remove a persisted session directory. Returns True if removed."""
        if os.path.isdir(path):
            shutil.rmtree(path)
            return True
        return False
