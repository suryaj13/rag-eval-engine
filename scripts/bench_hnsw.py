"""HNSW vs exact search: how much recall does the approximate graph give up, and what does it save?

For each embedder, build the exact (brute-force cosine) index and an HNSW graph over the same
chunks, then for each beam width `ef` measure, over the labelled queries:

* ANN recall@10: overlap between HNSW's top-10 chunks and the exact top-10 (index quality only),
* recall@5 and MRR@10 against the human labels (does the approximation change the eval result?),
* vectors scored per query (the work HNSW saves; exact scores every chunk),
* p50 query latency.

    python scripts/build_squad.py && bash scripts/download_glove.sh
    python scripts/bench_hnsw.py --embedders glove-100 hashing-512
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from rageval.chunking import chunk_text
from rageval.embed import get_embedder
from rageval.evaluate import load_jsonl
from rageval.hnsw import HNSWIndex
from rageval.index import InMemoryIndex
from rageval.metrics import dedupe, mrr, recall_at_k

ROOT = Path(__file__).resolve().parents[1]


def run(index, queries, k, ef=None):
    graph = getattr(index, "graph", None)
    start_dist = graph.n_distance if graph else 0
    lat, tops, r5, rr = [], [], 0.0, 0.0
    for q in queries:
        t0 = time.perf_counter()
        hits = index.search(q["query"], k=k, ef=ef) if ef else index.search(q["query"], k=k)
        lat.append((time.perf_counter() - t0) * 1000)
        tops.append([h.chunk.id for h in hits])
        ranked = dedupe([h.chunk.doc_id for h in hits])
        r5 += recall_at_k(ranked, set(q["relevant"]), 5)
        rr += mrr(ranked, set(q["relevant"]))
    n = len(queries)
    scored = (graph.n_distance - start_dist) / n if graph else len(index)
    return tops, r5 / n, rr / n, scored, statistics.median(lat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data/squad-dev/corpus.jsonl"))
    ap.add_argument("--queries", default=str(ROOT / "data/squad-dev/queries.jsonl"))
    ap.add_argument("--embedders", nargs="+", default=["glove-100", "hashing-512"])
    ap.add_argument("--chunk-size", type=int, default=400)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=64)
    ap.add_argument("--ef", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    corpus, queries = load_jsonl(a.corpus), load_jsonl(a.queries)
    chunks = [c for d in corpus for c in chunk_text(d["id"], d["text"], a.chunk_size, 0)]
    k = 10
    for name in a.embedders:
        emb = get_embedder(name)
        exact = InMemoryIndex(emb)
        exact.add(chunks)
        hnsw = HNSWIndex(emb, m=a.m, ef_construction=a.ef_construction, seed=a.seed)
        t0 = time.perf_counter()
        hnsw.add(chunks)
        build_s = time.perf_counter() - t0
        print(f"\n### {name}: {len(chunks)} chunks, {len(queries)} queries, "
              f"M={a.m}, ef_construction={a.ef_construction}, build {build_s:.1f}s, "
              f"graph {hnsw.graph.degree_stats()}")
        print("| search | ef | ANN recall@10 | recall@5 | MRR@10 | vectors scored / query "
              "| p50 latency (ms) |")
        print("|---|---|---|---|---|---|---|")
        truth, r5, rr, scored, p50 = run(exact, queries, k)
        print(f"| exact | - | 1.000 | {r5:.3f} | {rr:.3f} | {scored:.0f} | {p50:.2f} |")
        for ef in a.ef:
            tops, r5, rr, scored, p50 = run(hnsw, queries, k, ef)
            ann = sum(len(set(t) & set(g)) for t, g in zip(tops, truth)) / (k * len(queries))
            print(f"| hnsw | {ef} | {ann:.3f} | {r5:.3f} | {rr:.3f} | {scored:.0f} | {p50:.2f} |")


if __name__ == "__main__":
    main()
