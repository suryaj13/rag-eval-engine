"""HNSW (Hierarchical Navigable Small World) approximate nearest-neighbour search, from scratch.

This is the graph index pgvector, hnswlib, FAISS and most vector databases use. It trades
exactness for not scoring every vector on every query:

* Every vector gets a random top level drawn from a geometric distribution, so each layer up
  holds roughly 1/M of the layer below. Layer 0 holds everything.
* Each node keeps at most M links per layer (2M on layer 0), chosen with the "heuristic" from
  the paper: a candidate is kept only if it is closer to the new node than to any neighbour
  already kept. That spreads links out in different directions instead of clustering them.
* A query greedily walks down from the single top-level entry point, then runs a best-first
  beam search of width `ef` on layer 0. Larger `ef` = higher recall, more distance computations.

Vectors are L2-normalised on the way in and distance is 1 - cosine similarity.
Reference: Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search using
Hierarchical Navigable Small World graphs" (2016), algorithms 1, 2, 4 and 5.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .chunking import Chunk
from .embed import Embedder
from .index import Hit


class HNSW:
    """An HNSW graph over unit vectors. Insert-only; ids are insertion order (0, 1, 2, ...)."""

    def __init__(
        self,
        dim: int,
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 40,
        seed: int = 0,
    ):
        if dim <= 0:
            raise ValueError("dim must be positive")
        if m < 2:
            raise ValueError("m must be >= 2")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef_construction and ef_search must be >= 1")
        self.dim, self.m = dim, m
        self.m0 = 2 * m  # layer 0 is denser, as in the paper and hnswlib
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self._ml = 1.0 / math.log(m)  # level multiplier: P(level >= l) = m ** -l
        self._rng = np.random.default_rng(seed)
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self._links: list[dict[int, list[int]]] = []  # _links[layer][node] -> neighbour ids
        self._entry: int | None = None
        self.max_level = -1
        self.n_distance = 0  # distance computations so far (build + search), for cost reporting

    def __len__(self) -> int:
        return len(self._vecs)

    # ---- distances -------------------------------------------------------------------------

    def _dist(self, q: np.ndarray, ids: list[int]) -> np.ndarray:
        self.n_distance += len(ids)
        return 1.0 - self._vecs[ids] @ q

    # ---- core algorithms -------------------------------------------------------------------

    def _search_layer(
        self, q: np.ndarray, entry: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """Best-first beam search on one layer (algorithm 2). Returns up to `ef` (dist, id),
        nearest first."""
        visited = set(entry)
        d0 = self._dist(q, entry)
        candidates = [(float(d), i) for d, i in zip(d0, entry)]  # min-heap: next to expand
        heapq.heapify(candidates)
        results = [(-d, i) for d, i in candidates]  # max-heap on distance: current best ef
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)
        links = self._links[layer]
        while candidates:
            d, c = heapq.heappop(candidates)
            if d > -results[0][0]:
                break  # nearest unexpanded candidate is worse than our worst result: done
            fresh = [n for n in links[c] if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            for dn, n in zip(self._dist(q, fresh), fresh):
                dn = float(dn)
                if len(results) < ef or dn < -results[0][0]:
                    heapq.heappush(candidates, (dn, n))
                    heapq.heappush(results, (-dn, n))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted((-nd, i) for nd, i in results)

    def _select_neighbors(self, cands: list[tuple[float, int]], m: int) -> list[int]:
        """Neighbour-selection heuristic (algorithm 4). `cands` is (dist to base, id), sorted
        ascending. Keep c only if it is closer to the base than to every neighbour kept so far."""
        kept: list[int] = []
        for d, c in cands:
            if len(kept) >= m:
                break
            if not kept or float(self._dist(self._vecs[c], kept).min()) > d:
                kept.append(c)
        return kept

    def _random_level(self) -> int:
        return int(-math.log(1.0 - self._rng.random()) * self._ml)

    def _insert(self, i: int) -> None:
        q = self._vecs[i]
        level = self._random_level()
        while len(self._links) <= level:
            self._links.append({})
        for layer in range(level + 1):
            self._links[layer][i] = []
        if self._entry is None:
            self._entry, self.max_level = i, level
            return

        ep = [self._entry]
        for layer in range(self.max_level, level, -1):  # greedy descent above our level
            ep = [self._search_layer(q, ep, 1, layer)[0][1]]
        for layer in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(q, ep, self.ef_construction, layer)
            neighbors = self._select_neighbors(found, self.m)
            self._links[layer][i] = neighbors
            cap = self.m0 if layer == 0 else self.m
            for n in neighbors:  # links are bidirectional; shrink a neighbour that overflows
                nl = self._links[layer][n]
                nl.append(i)
                if len(nl) > cap:
                    ds = self._dist(self._vecs[n], nl)
                    order = np.argsort(ds, kind="stable")
                    self._links[layer][n] = self._select_neighbors(
                        [(float(ds[j]), nl[j]) for j in order], cap
                    )
            ep = [idx for _, idx in found]
        if level > self.max_level:
            self._entry, self.max_level = i, level

    # ---- public API ------------------------------------------------------------------------

    def add(self, vecs: np.ndarray) -> None:
        """Insert rows of `vecs` (n, dim). They are L2-normalised first."""
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise ValueError(f"expected shape (n, {self.dim}), got {vecs.shape}")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        start = len(self._vecs)
        self._vecs = np.vstack([self._vecs, vecs / norms])
        for i in range(start, len(self._vecs)):
            self._insert(i)

    def search(self, q: np.ndarray, k: int = 10, ef: int | None = None) -> list[tuple[int, float]]:
        """Approximate top-k as (id, cosine similarity), best first. The beam width is
        max(ef or ef_search, k): you cannot return k results from a narrower beam."""
        if k < 1:
            raise ValueError("k must be >= 1")
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"query has dim {q.shape[0]}, index has dim {self.dim}")
        if self._entry is None:
            return []
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm
        ef = max(ef or self.ef_search, k)
        ep = [self._entry]
        for layer in range(self.max_level, 0, -1):
            ep = [self._search_layer(q, ep, 1, layer)[0][1]]
        found = self._search_layer(q, ep, ef, 0)[:k]
        return [(i, 1.0 - d) for d, i in found]

    def degree_stats(self) -> dict[str, float]:
        """Layer-0 out-degree and level counts: a quick sanity check on graph shape."""
        deg = [len(v) for v in self._links[0].values()] if self._links else [0]
        return {
            "nodes": len(self),
            "levels": self.max_level + 1,
            "mean_degree_l0": float(np.mean(deg)),
            "max_degree_l0": float(max(deg)),
        }


class HNSWIndex:
    """Same interface as `InMemoryIndex` (add chunks, search text), backed by an HNSW graph."""

    def __init__(
        self,
        embedder: Embedder,
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 40,
        seed: int = 0,
    ):
        self.embedder = embedder
        self.name = f"{embedder.name} hnsw(M={m}, ef={ef_search})"
        self.chunks: list[Chunk] = []
        self._params = {
            "m": m, "ef_construction": ef_construction, "ef_search": ef_search, "seed": seed
        }
        self.graph: HNSW | None = None

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = self.embedder.embed([c.text for c in chunks])
        if self.graph is None:
            self.graph = HNSW(vecs.shape[1], **self._params)
        self.graph.add(vecs)
        self.chunks.extend(chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, k: int = 10, ef: int | None = None) -> list[Hit]:
        if self.graph is None:
            return []
        q = self.embedder.embed([query])[0]
        return [Hit(self.chunks[i], s) for i, s in self.graph.search(q, k=k, ef=ef)]
