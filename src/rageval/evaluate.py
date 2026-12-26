"""Run a labeled query set against a retrieval config and report metrics."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .bm25 import BM25Index, HybridIndex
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
    # mean (query, passage) pairs the reranker scored per query: its cost, which depth sets
    rerank_pairs: float = 0.0

    def row(self) -> str:
        return (
            f"| {self.config} | {self.recall_at_5:.3f} | {self.recall_at_10:.3f} "
            f"| {self.mrr:.3f} | {self.ndcg_at_10:.3f} | {self.p50_ms:.1f} |"
        )


TABLE_HEADER = (
    "| config | recall@5 | recall@10 | MRR | nDCG@10 | p50 latency (ms) |\n"
    "|---|---|---|---|---|---|"
)


def load_jsonl(path: str | Path) -> list[dict]:
    # Not str.splitlines(): it also splits on U+2028 and friends, which are legal inside JSON.
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_index(spec: str) -> InMemoryIndex | BM25Index | HybridIndex | HNSWIndex:
    """`bm25`, any embedder name, `hnsw:<embedder>` (approximate search over that embedder,
    default HNSW params), `pgvector:<embedder>` / `pgvector-exact:<embedder>` (Postgres +
    pgvector with or without an HNSW index; needs `RAGEVAL_PG_DSN`), or `hybrid:<a>+<b>`
    (reciprocal rank fusion)."""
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
        a, b = spec.removeprefix("hybrid:").split("+")
        return HybridIndex(make_index(a), make_index(b))
    if spec == "bm25":
        return BM25Index()
    return InMemoryIndex(get_embedder(spec))


def build_index(corpus: list[dict], embedder: Embedder | str, size: int, overlap: int):
    index = make_index(embedder) if isinstance(embedder, str) else InMemoryIndex(embedder)
    for doc in corpus:
        index.add(chunk_text(doc["id"], doc["text"], size=size, overlap=overlap))
    return index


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
    r5 = r10 = rr = nd = 0.0
    latencies = []
    for q in queries:
        relevant = set(q["relevant"])
        t0 = time.perf_counter()
        hits = reranker.rerank(q["query"], index.search(q["query"], k=candidates))
        latencies.append((time.perf_counter() - t0) * 1000)
        exclude = set(q.get("exclude", ()))
        ranked = [d for d in dedupe([h.chunk.doc_id for h in hits]) if d not in exclude]
        r5 += recall_at_k(ranked, relevant, 5)
        r10 += recall_at_k(ranked, relevant, 10)
        rr += mrr(ranked, relevant)
        nd += ndcg_at_k(ranked, q.get("grades", relevant), 10)
    n = max(len(queries), 1)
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
        rerank_pairs=(getattr(reranker, "pairs_scored", 0) - pairs_before) / n,
    )
