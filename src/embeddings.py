"""Sentence Transformer embeddings for CloudLit AI.

The model is loaded lazily so importing this module does not download weights.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


class TextEmbedder:
    """Create normalized dense vectors from text using Sentence Transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        device: str | None = None,
        model: Any | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = model

    def _load_model(self) -> Any:
        """Load model weights only when embeddings are first requested."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise ImportError(
                    "sentence-transformers is required. Install it with "
                    "'pip install sentence-transformers'."
                ) from error
            options: dict[str, str] = {}
            if self.device is not None:
                options["device"] = self.device
            self._model = SentenceTransformer(self.model_name, **options)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into a 2D float32 array with unit-normalized rows."""
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not one string")
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Every item in texts must be a string")
        if any(not text.strip() for text in texts):
            raise ValueError("texts cannot contain empty or whitespace-only strings")

        vectors = self._load_model().encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Embedding model returned an unexpected array shape")
        if not np.isfinite(vectors).all():
            raise ValueError("Embedding model returned non-finite values")
        return vectors
