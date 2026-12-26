"""Rerankers rescore the top-N hits from the index. Ablating them is the point.

A cross-encoder reads the query and each passage together, so it costs one model forward pass
per (query, passage) pair. `depth` caps how many of the retrieved candidates it rescores: the
rest keep the retriever's order below the reranked block. Depth is the reranker's cost knob,
so every reranker counts the pairs it scored.
"""

from __future__ import annotations

from typing import Protocol

from .index import Hit


class Reranker(Protocol):
    name: str
    pairs_scored: int

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class PairScorer(Protocol):
    """What `sentence_transformers.CrossEncoder` provides: one relevance score per pair."""

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = ...): ...


class NoopReranker:
    name = "none"
    pairs_scored = 0

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        return hits


class CrossEncoderReranker:
    """Rescore the first `depth` hits (all of them when `depth` is None) with a cross-encoder.

    `model` is a Hugging Face id, a local directory, or an already loaded scorer with a
    `predict(pairs, batch_size=...)` method (used by the tests, so they need no download).
    Ties keep the retriever's order, so a reranker that scores everything equal changes nothing.
    """

    def __init__(self, model: str | PairScorer = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 depth: int | None = None, batch_size: int = 32, name: str | None = None):
        if depth is not None and depth < 1:
            raise ValueError(f"rerank depth must be at least 1, got {depth}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        if isinstance(model, str):
            from sentence_transformers import CrossEncoder  # optional dep

            base = model.rstrip("/").split("/")[-1]
            model = CrossEncoder(model)
        else:
            base = type(model).__name__
        self._model, self.depth, self.batch_size = model, depth, batch_size
        base = name or base
        self.name = base if depth is None else f"{base}@{depth}"
        self.pairs_scored = 0

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        head = hits if self.depth is None else hits[: self.depth]
        if not head:
            return hits
        scores = self._model.predict([(query, h.chunk.text) for h in head],
                                     batch_size=self.batch_size)
        scores = [float(s) for s in scores]
        if len(scores) != len(head):
            raise ValueError(f"reranker returned {len(scores)} scores for {len(head)} passages")
        self.pairs_scored += len(head)
        # sorted() is stable, so equal scores keep the retriever's order
        order = sorted(range(len(head)), key=lambda i: -scores[i])
        return [Hit(head[i].chunk, scores[i]) for i in order] + hits[len(head):]


def get_reranker(name: str, depth: int | None = None) -> Reranker:
    return NoopReranker() if name in ("", "none") else CrossEncoderReranker(name, depth=depth)
