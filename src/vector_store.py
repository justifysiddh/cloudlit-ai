"""In-memory FAISS vector store using cosine similarity."""
from __future__ import annotations

from typing import Any, Sequence

import faiss
import numpy as np


class FaissVectorStore:
    """Store vectors and metadata, then retrieve nearest items by cosine score."""

    def __init__(self, dimension: int | None = None) -> None:
        if dimension is not None and dimension <= 0:
            raise ValueError("dimension must be greater than 0")
        self.dimension = dimension
        self.index: faiss.IndexFlatIP | None = (
            faiss.IndexFlatIP(dimension) if dimension is not None else None
        )
        self.metadata: list[dict[str, Any]] = []

    @staticmethod
    def _prepare_vectors(vectors: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError("vectors must be a 2D array")
        if array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("vectors must not be empty")
        if not np.isfinite(array).all():
            raise ValueError("vectors must contain only finite values")
        norms = np.linalg.norm(array, axis=1)
        if np.any(norms == 0):
            raise ValueError("zero-length vectors cannot be indexed")
        array = np.ascontiguousarray(array.copy())
        faiss.normalize_L2(array)
        return array

    def add(
        self,
        vectors: Sequence[Sequence[float]] | np.ndarray,
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        """Add vectors and one metadata dictionary per vector."""
        prepared = self._prepare_vectors(vectors)
        if self.dimension is None:
            self.dimension = int(prepared.shape[1])
            self.index = faiss.IndexFlatIP(self.dimension)
        if prepared.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension {prepared.shape[1]} does not match "
                f"index dimension {self.dimension}"
            )

        if metadata is None:
            metadata = [{} for _ in range(prepared.shape[0])]
        if len(metadata) != prepared.shape[0]:
            raise ValueError("metadata count must match the number of vectors")
        if any(not isinstance(item, dict) for item in metadata):
            raise TypeError("each metadata item must be a dictionary")

        assert self.index is not None
        self.index.add(prepared)
        self.metadata.extend(dict(item) for item in metadata)

    def search(
        self,
        query_vector: Sequence[float] | np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Return the top matching metadata records and cosine similarity scores."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if self.index is None or self.index.ntotal == 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if query.ndim != 2 or query.shape[0] != 1:
            raise ValueError("query_vector must contain exactly one vector")
        if query.shape[1] != self.dimension:
            raise ValueError("query vector dimension does not match the index")
        if not np.isfinite(query).all():
            raise ValueError("query vector must contain only finite values")
        if np.linalg.norm(query[0]) == 0:
            raise ValueError("query vector must not be a zero vector")

        query = np.ascontiguousarray(query.copy())
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, min(top_k, self.index.ntotal))

        results = []
        for score, index_id in zip(scores[0], indices[0]):
            if index_id < 0:
                continue
            results.append({
                "index": int(index_id),
                "score": float(score),
                "metadata": self.metadata[int(index_id)],
            })
        return results
