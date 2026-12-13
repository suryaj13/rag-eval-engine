"""pgvector HNSW vs pgvector exact (and vs the in-process indexes) on the same chunks.

For each embedder, load the chunks into one Postgres table with an HNSW index, then measure
over the labelled queries:

* exact: `search(exact=True)` turns index scans off, so Postgres scores every row (seq scan),
* HNSW at each `hnsw.ef_search` value,
* ANN recall@10 (overlap with the exact top-10), recall@5 and MRR@10 against the human labels,
* p50 query latency, which here includes embedding the query and one round trip to Postgres.

    python scripts/build_squad.py && bash scripts/download_glove.sh
    RAGEVAL_PG_DSN=postgresql://postgres:postgres@localhost/rageval \\
        python scripts/bench_pgvector.py --embedders glove-100 hashing-512
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from rageval.chunking import chunk_text
from rageval.embed import get_embedder
from rageval.evaluate import load_jsonl
from rageval.metrics import dedupe, mrr, recall_at_k
from rageval.pgvector_index import PgVectorIndex

ROOT = Path(__file__).resolve().parents[1]


def run(pg: PgVectorIndex, queries, k, ef=None, exact=False):
    lat, tops, r5, rr = [], [], 0.0, 0.0
    for q in queries:
        t0 = time.perf_counter()
        hits = pg.search(q["query"], k=k, ef=ef, exact=exact)
        lat.append((time.perf_counter() - t0) * 1000)
        tops.append([h.chunk.id for h in hits])
        ranked = dedupe([h.chunk.doc_id for h in hits])
        r5 += recall_at_k(ranked, set(q["relevant"]), 5)
        rr += mrr(ranked, set(q["relevant"]))
    n = len(queries)
    return tops, r5 / n, rr / n, statistics.median(lat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data/squad-dev/corpus.jsonl"))
    ap.add_argument("--queries", default=str(ROOT / "data/squad-dev/queries.jsonl"))
    ap.add_argument("--embedders", nargs="+", default=["glove-100", "hashing-512"])
    ap.add_argument("--chunk-size", type=int, default=400)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=64)
    ap.add_argument("--ef", type=int, nargs="+", default=[10, 40, 160])
    ap.add_argument("--dsn", default=None, help="defaults to $RAGEVAL_PG_DSN")
    a = ap.parse_args()

    corpus, queries = load_jsonl(a.corpus), load_jsonl(a.queries)
    chunks = [c for d in corpus for c in chunk_text(d["id"], d["text"], a.chunk_size, 0)]
    k = 10
    for name in a.embedders:
        pg = PgVectorIndex(
            get_embedder(name), dsn=a.dsn, table="bench_pgvector", mode="hnsw",
            m=a.m, ef_construction=a.ef_construction,
        )
        t0 = time.perf_counter()
        pg.add(chunks)  # embed + COPY, HNSW index maintained on insert
        build_s = time.perf_counter() - t0
        pg._conn.execute("ANALYZE bench_pgvector")
        plan = pg.explain(queries[0]["query"])
        assert "Index Scan" in plan, f"HNSW index not used:\n{plan}"
        print(f"\n### {name}: {len(chunks)} chunks, {len(queries)} queries, M={a.m}, "
              f"ef_construction={a.ef_construction}, load+index {build_s:.1f}s")
        print("| search | ef | ANN recall@10 | recall@5 | MRR@10 | p50 latency (ms) |")
        print("|---|---|---|---|---|---|")
        truth, r5, rr, p50 = run(pg, queries, k, exact=True)
        print(f"| pgvector exact (seq scan) | - | 1.000 | {r5:.3f} | {rr:.3f} | {p50:.2f} |")
        for ef in a.ef:
            tops, r5, rr, p50 = run(pg, queries, k, ef=ef)
            ann = sum(len(set(t) & set(g)) for t, g in zip(tops, truth)) / (k * len(queries))
            print(f"| pgvector HNSW | {ef} | {ann:.3f} | {r5:.3f} | {rr:.3f} | {p50:.2f} |")
        pg.close(drop=True)


if __name__ == "__main__":
    main()
