"""BM25 lexical index with the same `add` / `search` interface as InMemoryIndex."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from .chunking import Chunk
from .index import Hit

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were", "will", "with", "what", "which", "who", "whom", "when", "where", "why", "how", "did", "do", "does"]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """Okapi BM25 over an inverted index. k1/b defaults follow the usual Lucene settings."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.name = "bm25"
        self.chunks: list[Chunk] = []
        self._lens: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def add(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            idx = len(self.chunks)
            self.chunks.append(c)
            toks = tokenize(c.text)
            self._lens.append(len(toks))
            for term, tf in Counter(toks).items():
                self._postings[term].append((idx, tf))

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        n = len(self.chunks)
        if n == 0:
            return []
        avg = sum(self._lens) / n
        scores = np.zeros(n, dtype=np.float32)
        for term in set(tokenize(query)):
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for i, tf in plist:
                norm = tf + self.k1 * (1 - self.b + self.b * self._lens[i] / avg)
                scores[i] += idf * tf * (self.k1 + 1) / norm
        k = min(k, n)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]


class HybridIndex:
    """Reciprocal rank fusion of two retrievers: score = sum 1 / (rrf_k + rank)."""

    def __init__(self, a, b, rrf_k: int = 60, depth: int = 100):
        self.a, self.b, self.rrf_k, self.depth = a, b, rrf_k, depth
        self.name = f"hybrid({a.name} + {b.name})"

    def add(self, chunks: list[Chunk]) -> None:
        self.a.add(chunks)
        self.b.add(chunks)

    def __len__(self) -> int:
        return len(self.a)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for index in (self.a, self.b):
            for rank, hit in enumerate(index.search(query, k=self.depth), start=1):
                fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1.0 / (self.rrf_k + rank)
                by_id[hit.chunk.id] = hit.chunk
        best = sorted(fused, key=lambda cid: -fused[cid])[:k]
        return [Hit(by_id[cid], fused[cid]) for cid in best]
