"""Run a labeled query set against a retrieval config and report metrics."""

from __future__ import annotations

import json
import math
import re
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path

from .bm25 import BM25Index, HybridIndex, RM3Index
from .chunking import chunk_text
from .embed import Embedder
from .hnsw import HNSWIndex
from .index import InMemoryIndex
from .metrics import dedupe, mrr, ndcg_at_k, recall_at_k
from .rerank import NoopReranker, Reranker


@dataclass
class EvalResult:
    config: str
    n_queries: int
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_10: float
    p50_ms: float
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    queries_per_s: float = 0.0  # queries / total search time, one query at a time
    # mean (query, passage) pairs the reranker scored per query: its cost, which depth sets
    rerank_pairs: float = 0.0
    # per-query scores by metric name (see METRICS), in query order, for paired significance tests
    per_query: dict[str, list[float]] = field(default_factory=dict, repr=False)

    def row(self) -> str:
        return (
            f"| {self.config} | {self.recall_at_5:.3f} | {self.recall_at_10:.3f} "
            f"| {self.mrr:.3f} | {self.ndcg_at_10:.3f} | {self.p50_ms:.1f} |"
        )


METRICS = ("recall@5", "recall@10", "mrr", "ndcg@10")

TABLE_HEADER = (
    "| config | recall@5 | recall@10 | MRR | nDCG@10 | p50 latency (ms) |\n"
    "|---|---|---|---|---|---|"
)


COST_HEADER = (
    "| config | chunks | model load (s) | index build (s) | index memory (MB) | p50 (ms) "
    "| p95 (ms) | p99 (ms) | queries/s |\n"
    "|---|---|---|---|---|---|---|---|---|"
)


@dataclass
class BuildCost:
    """What building an index cost: wall time, and the memory it keeps once built."""

    chunks: int
    build_s: float  # chunking, embedding and indexing the corpus
    load_s: float = 0.0  # loading models / word vectors first (0 when already loaded)
    # bytes the finished index holds on the Python heap (numpy arrays included), by tracemalloc;
    # None when not measured, or when the index lives in another process (pgvector)
    memory_bytes: int | None = None


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile: the smallest value with at least q% of `values` at or below it.

    Always one of the measured values (no interpolation), so p99 of 100 latencies is the
    second worst, not a blend. 0.0 for no values.
    """
    if not 0 < q <= 100:
        raise ValueError(f"q must be in (0, 100], got {q}")
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q / 100 * len(ordered))) - 1]


def cost_row(result: EvalResult, cost: BuildCost) -> str:
    mem = "-" if cost.memory_bytes is None else f"{cost.memory_bytes / 2**20:.1f}"
    return (
        f"| {result.config} | {cost.chunks:,} | {cost.load_s:.2f} | {cost.build_s:.2f} | {mem} "
        f"| {result.p50_ms:.2f} | {result.p95_ms:.2f} | {result.p99_ms:.2f} "
        f"| {result.queries_per_s:,.0f} |"
    )


def load_jsonl(path: str | Path) -> list[dict]:
    # Not str.splitlines(): it also splits on U+2028 and friends, which are legal inside JSON.
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_index(spec: str) -> InMemoryIndex | BM25Index | HybridIndex | HNSWIndex:
    """`bm25`, `bm25-rm3` (BM25 with RM3 query expansion, see `_make_rm3` for options),
    any embedder name, `hnsw:<embedder>` (approximate search over that embedder,
    default HNSW params), `pgvector:<embedder>` / `pgvector-exact:<embedder>` (Postgres +
    pgvector with or without an HNSW index; needs `RAGEVAL_PG_DSN`), or `hybrid:<a>+<b>`
    (reciprocal rank fusion), optionally weighted: `hybrid:<a>+<b>@rrf=0.7` or
    `hybrid:<a>+<b>@score=0.85` (min-max score fusion), the weight going to <a>."""
    from .embed import get_embedder

    for prefix, mode in (("pgvector:", "hnsw"), ("pgvector-exact:", "exact")):
        if spec.startswith(prefix):
            inner = spec.removeprefix(prefix)
            if not inner or inner == "bm25" or ":" in inner:
                raise ValueError(f"pgvector needs a dense embedder name, got {inner!r}")
            from .pgvector_index import PgVectorIndex

            # One table per (mode, embedder) so two pgvector retrievers in a run don't collide.
            table = "rageval_" + re.sub(r"[^a-z0-9]+", "_", f"{mode}_{inner}".lower())[:50]
            return PgVectorIndex(get_embedder(inner), table=table, mode=mode)
    if spec.startswith("hnsw:"):
        inner = spec.removeprefix("hnsw:")
        if not inner or inner == "bm25" or ":" in inner:
            raise ValueError(f"hnsw needs a dense embedder name, got {inner!r}")
        return HNSWIndex(get_embedder(inner))
    if spec.startswith("hybrid:"):
        parts, _, opt = spec.removeprefix("hybrid:").partition("@")
        a, plus, b = parts.partition("+")
        if not (plus and a and b):
            raise ValueError(f"hybrid needs two retrievers as hybrid:<a>+<b>, got {spec!r}")
        if not opt:
            return HybridIndex(make_index(a), make_index(b))
        fusion, eq, w = opt.partition("=")
        try:
            weight = float(w)
        except ValueError:
            weight = -1.0
        if fusion not in ("rrf", "score") or not eq or not 0 <= weight <= 1:
            raise ValueError(f"hybrid options look like @rrf=0.7 or @score=0.85 (weight on <a>, "
                             f"in [0, 1]), got {opt!r}")
        return HybridIndex(make_index(a), make_index(b), weight=weight, fusion=fusion)
    if spec == "bm25":
        return BM25Index()
    if spec.startswith("bm25-rm3"):
        return _make_rm3(spec)
    return InMemoryIndex(get_embedder(spec))


def _make_rm3(spec: str) -> RM3Index:
    """`bm25-rm3`, or with options: `bm25-rm3@fb=10,terms=10,orig=0.5` (any subset)."""
    rest = spec.removeprefix("bm25-rm3")
    if not rest:
        return RM3Index()
    names = {"fb": ("fb_docs", int), "terms": ("fb_terms", int), "orig": ("orig_weight", float)}
    kwargs = {}
    if rest.startswith("@"):
        for part in rest[1:].split(","):
            key, eq, val = part.partition("=")
            if key not in names or not eq:
                break
            arg, cast = names[key]
            try:
                kwargs[arg] = cast(val)
            except ValueError:
                break
        else:
            return RM3Index(**kwargs)
    raise ValueError(f"rm3 options look like bm25-rm3@fb=10,terms=10,orig=0.5, got {spec!r}")


def build_index(corpus: list[dict], embedder: Embedder | str, size: int, overlap: int):
    index = make_index(embedder) if isinstance(embedder, str) else InMemoryIndex(embedder)
    return _fill(index, corpus, size, overlap)


def _fill(index, corpus: list[dict], size: int, overlap: int):
    for doc in corpus:
        index.add(chunk_text(doc["id"], doc["text"], size=size, overlap=overlap))
    return index


def build_index_with_cost(corpus: list[dict], embedder: Embedder | str, size: int, overlap: int,
                          memory: bool = False):
    """`build_index`, plus a `BuildCost`. Returns (index, cost).

    Model loading (`make_index`, which loads GloVe or a sentence-transformers model the first
    time a process asks for it) is timed apart from the build itself. The timed build runs
    without tracing. With `memory=True` a second, identical build runs under tracemalloc
    (which slows allocation, so it is never the timed one) and reports the bytes still
    allocated once it is done, i.e. what the index keeps; the model is already loaded by
    then, so it is not counted. pgvector keeps its data in Postgres: memory not measured.
    """
    t0 = time.perf_counter()
    index = make_index(embedder) if isinstance(embedder, str) else InMemoryIndex(embedder)
    t1 = time.perf_counter()
    _fill(index, corpus, size, overlap)
    cost = BuildCost(len(index), time.perf_counter() - t1, load_s=t1 - t0)
    spec = embedder if isinstance(embedder, str) else ""
    if memory and "pgvector" not in spec:
        already = tracemalloc.is_tracing()
        if not already:
            tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            twin = build_index(corpus, embedder, size, overlap)
            cost.memory_bytes = max(0, tracemalloc.get_traced_memory()[0] - before)
            del twin
        finally:
            if not already:
                tracemalloc.stop()
    return index, cost


def evaluate(
    index: InMemoryIndex | BM25Index | HybridIndex | HNSWIndex,
    queries: list[dict],
    reranker: Reranker | None = None,
    candidates: int = 50,
) -> EvalResult:
    """`queries` rows look like {"query": str, "relevant": [doc_id, ...]}. Scored at doc level.

    Optional row keys: `grades` ({doc_id: grade}) makes nDCG use graded relevance, and `exclude`
    ([doc_id, ...]) drops documents from the ranking before it is scored.
    """
    reranker = reranker or NoopReranker()
    pairs_before = getattr(reranker, "pairs_scored", 0)
    per_query: dict[str, list[float]] = {m: [] for m in METRICS}
    latencies = []
    for q in queries:
        relevant = set(q["relevant"])
        t0 = time.perf_counter()
        hits = reranker.rerank(q["query"], index.search(q["query"], k=candidates))
        latencies.append((time.perf_counter() - t0) * 1000)
        exclude = set(q.get("exclude", ()))
        ranked = [d for d in dedupe([h.chunk.doc_id for h in hits]) if d not in exclude]
        per_query["recall@5"].append(recall_at_k(ranked, relevant, 5))
        per_query["recall@10"].append(recall_at_k(ranked, relevant, 10))
        per_query["mrr"].append(mrr(ranked, relevant))
        per_query["ndcg@10"].append(ndcg_at_k(ranked, q.get("grades", relevant), 10))
    n = max(len(queries), 1)
    r5, r10, rr, nd = (sum(per_query[m]) for m in METRICS)
    total_s = sum(latencies) / 1000
    latencies.sort()
    p50 = latencies[len(latencies) // 2] if latencies else 0.0
    return EvalResult(
        config=f"{index.name} + {reranker.name}",
        n_queries=len(queries),
        recall_at_5=r5 / n,
        recall_at_10=r10 / n,
        mrr=rr / n,
        ndcg_at_10=nd / n,
        p50_ms=p50,
        p95_ms=percentile(latencies, 95),
        p99_ms=percentile(latencies, 99),
        queries_per_s=len(queries) / total_s if total_s > 0 else 0.0,
        rerank_pairs=(getattr(reranker, "pairs_scored", 0) - pairs_before) / n,
        per_query=per_query,
    )
