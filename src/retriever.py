"""Question-to-passage retrieval for CloudLit AI."""
from __future__ import annotations

from typing import Any, Sequence

from src.embeddings import TextEmbedder
from src.vector_store import FaissVectorStore


class Retriever:
    """Embed paper chunks and retrieve relevant passages for a question."""

    def __init__(
        self,
        embedder: TextEmbedder | None = None,
        vector_store: FaissVectorStore | None = None,
    ) -> None:
        self.embedder = embedder or TextEmbedder()
        self.vector_store = vector_store or FaissVectorStore()

    def add_chunks(self, chunks: Sequence[dict[str, Any]]) -> int:
        """Embed and index chunks; return the number of indexed chunks."""
        if not chunks:
            return 0

        texts: list[str] = []
        metadata: list[dict[str, Any]] = []
        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise TypeError("Each chunk must be a dictionary")
            text = chunk.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Each chunk must contain non-empty text")
            if "page_number" not in chunk:
                raise ValueError("Each chunk must contain page_number")
            texts.append(text)
            metadata.append(dict(chunk))

        embeddings = self.embedder.encode(texts)
        self.vector_store.add(embeddings, metadata)
        return len(texts)

    def retrieve(self, question: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return ranked passages with similarity scores and page metadata."""
        if not isinstance(question, str):
            raise TypeError("question must be a string")
        if not question.strip():
            raise ValueError("question cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        if self.vector_store.index is None or self.vector_store.index.ntotal == 0:
            return []

        query_embedding = self.embedder.encode([question])
        matches = self.vector_store.search(query_embedding[0], top_k=top_k)

        results: list[dict[str, Any]] = []
        for match in matches:
            item = dict(match["metadata"])
            item["score"] = match["score"]
            item["index"] = match["index"]
            results.append(item)
        return results
