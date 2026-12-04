"""Vector indexes. In-memory cosine search now; pgvector backend on the roadmap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chunking import Chunk
from .embed import Embedder


@dataclass
class Hit:
    chunk: Chunk
    score: float


class InMemoryIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.name = embedder.name
        self.chunks: list[Chunk] = []
        self._vecs: np.ndarray | None = None

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = self.embedder.embed([c.text for c in chunks])
        self.chunks.extend(chunks)
        self._vecs = vecs if self._vecs is None else np.vstack([self._vecs, vecs])

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        if self._vecs is None:
            return []
        q = self.embedder.embed([query])[0]
        scores = self._vecs @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]
