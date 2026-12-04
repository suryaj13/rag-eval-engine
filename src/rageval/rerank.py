"""Rerankers rescore the top-N hits from the index. Ablating them is the point."""

from __future__ import annotations

from typing import Protocol

from .index import Hit


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class NoopReranker:
    name = "none"

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        return hits


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder  # optional dep

        self._model = CrossEncoder(model)
        self.name = model.split("/")[-1]

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return hits
        scores = self._model.predict([(query, h.chunk.text) for h in hits])
        ranked = sorted(zip(hits, scores), key=lambda p: -p[1])
        return [Hit(h.chunk, float(s)) for h, s in ranked]


def get_reranker(name: str) -> Reranker:
    return NoopReranker() if name in ("", "none") else CrossEncoderReranker(name)
