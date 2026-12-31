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
        return self.search_weighted(dict.fromkeys(tokenize(query), 1.0), k)

    def search_weighted(self, weights: dict[str, float], k: int = 10) -> list[Hit]:
        """BM25 where each query term's contribution is multiplied by its weight.

        `search` is this with every distinct query term at weight 1; RM3 passes an expanded,
        weighted query.
        """
        n = len(self.chunks)
        if n == 0:
            return []
        avg = sum(self._lens) / n
        scores = np.zeros(n, dtype=np.float32)
        for term, w in weights.items():
            plist = self._postings.get(term)
            if not plist or w <= 0:
                continue
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for i, tf in plist:
                norm = tf + self.k1 * (1 - self.b + self.b * self._lens[i] / avg)
                scores[i] += w * idf * tf * (self.k1 + 1) / norm
        k = min(k, n)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]


class RM3Index:
    """BM25 with RM3 query expansion (pseudo-relevance feedback), searched in two passes.

    1. BM25 the query; treat the top `fb_docs` chunks as if they were relevant.
    2. Relevance model (RM1): P(w|R) = sum over those chunks d of P(w|d) * P(d|q), where P(w|d)
       is w's share of d's terms and P(d|q) is d's first-pass score normalised to sum to 1.
       Keep the `fb_terms` most likely words (stopwords are already gone), renormalised.
    3. RM3: mix with the original query, P(w|q') = orig * P(w|q) + (1 - orig) * P(w|R), with the
       query's own terms weighted by their counts in it, and BM25 again with those weights.

    It adds words the query didn't use but its best matches share, which helps when queries and
    passages describe the same thing in different words, and hurts when the first pass is
    wrong (the expansion then drifts toward the wrong topic). Defaults follow Anserini's RM3
    (10 feedback docs, 10 terms, original query weight 0.5).
    """

    def __init__(self, fb_docs: int = 10, fb_terms: int = 10, orig_weight: float = 0.5,
                 base: BM25Index | None = None):
        if fb_docs < 1 or fb_terms < 1:
            raise ValueError("fb_docs and fb_terms must be at least 1")
        if not 0 <= orig_weight <= 1:
            raise ValueError(f"orig_weight must be in [0, 1], got {orig_weight}")
        self.base = base or BM25Index()
        self.fb_docs, self.fb_terms, self.orig_weight = fb_docs, fb_terms, orig_weight
        default = (fb_docs, fb_terms, orig_weight) == (10, 10, 0.5)
        self.name = "bm25-rm3" + ("" if default else
                                  f"(fb={fb_docs}, terms={fb_terms}, orig={orig_weight:g})")

    def add(self, chunks: list[Chunk]) -> None:
        self.base.add(chunks)

    def __len__(self) -> int:
        return len(self.base)

    def expand(self, query: str) -> dict[str, float]:
        """The weighted query RM3 searches with (term -> weight, summing to 1); {} if no hits."""
        q_terms = Counter(tokenize(query))
        first = self.base.search_weighted(dict.fromkeys(q_terms, 1.0), k=self.fb_docs)
        if not first:
            return {}
        total = sum(h.score for h in first)
        rel: Counter[str] = Counter()
        for h in first:
            terms = Counter(tokenize(h.chunk.text))
            length = sum(terms.values())
            for w, tf in terms.items():
                rel[w] += (tf / length) * (h.score / total)
        top = rel.most_common(self.fb_terms)
        top_mass = sum(p for _, p in top)
        q_len = sum(q_terms.values())
        mixed: dict[str, float] = {}
        for w, tf in q_terms.items():
            mixed[w] = self.orig_weight * tf / q_len
        for w, p in top:
            mixed[w] = mixed.get(w, 0.0) + (1 - self.orig_weight) * p / top_mass
        return mixed

    def search(self, query: str, k: int = 10) -> list[Hit]:
        weights = self.expand(query)
        return self.base.search_weighted(weights, k) if weights else []


class HybridIndex:
    """Fuse two retrievers.

    fusion="rrf":   score = w * 1/(rrf_k + rank_a) + (1 - w) * 1/(rrf_k + rank_b)
    fusion="score": min-max normalize each retriever's scores over its top `depth`, then
                    score = w * norm_a + (1 - w) * norm_b (missing hits count as 0)
    `weight` is the share given to retriever `a`; 0.5 is the classic unweighted fusion.
    """

    def __init__(self, a, b, rrf_k: int = 60, depth: int = 100, weight: float = 0.5,
                 fusion: str = "rrf"):
        if fusion not in ("rrf", "score"):
            raise ValueError("fusion must be 'rrf' or 'score'")
        self.a, self.b, self.rrf_k, self.depth = a, b, rrf_k, depth
        self.weight, self.fusion = weight, fusion
        tag = "" if (weight == 0.5 and fusion == "rrf") else f", {fusion} w={weight:g}"
        self.name = f"hybrid({a.name} + {b.name}{tag})"

    def add(self, chunks: list[Chunk]) -> None:
        self.a.add(chunks)
        self.b.add(chunks)

    def __len__(self) -> int:
        return len(self.a)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for index, w in ((self.a, self.weight), (self.b, 1.0 - self.weight)):
            hits = index.search(query, k=self.depth)
            if self.fusion == "score" and hits:
                hi, lo = hits[0].score, hits[-1].score
                span = (hi - lo) or 1.0
            for rank, hit in enumerate(hits, start=1):
                if self.fusion == "rrf":
                    s = 2.0 * w / (self.rrf_k + rank)  # x2 keeps w=0.5 identical to plain RRF
                else:
                    s = w * (hit.score - lo) / span
                fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + s
                by_id[hit.chunk.id] = hit.chunk
        best = sorted(fused, key=lambda cid: -fused[cid])[:k]
        return [Hit(by_id[cid], fused[cid]) for cid in best]
