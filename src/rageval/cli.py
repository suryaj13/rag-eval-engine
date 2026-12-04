"""`rageval eval` runs every embedder x reranker combo and prints a markdown table."""

from __future__ import annotations

import argparse

from .evaluate import TABLE_HEADER, build_index, evaluate, load_jsonl
from .rerank import get_reranker


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rageval")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval", help="run retrieval evals and print a results table")
    e.add_argument("--corpus", default="data/sample/corpus.jsonl")
    e.add_argument("--queries", default="data/sample/queries.jsonl")
    e.add_argument("--embedders", "--retrievers", nargs="+", default=["hashing-512"],
                   help="embedder names, bm25, or hybrid:<a>+<b>")
    e.add_argument("--rerankers", nargs="+", default=["none"])
    e.add_argument("--chunk-size", type=int, default=200)
    e.add_argument("--overlap", type=int, default=40)

    args = p.parse_args(argv)
    corpus, queries = load_jsonl(args.corpus), load_jsonl(args.queries)

    print(TABLE_HEADER)
    for emb_name in args.embedders:
        index = build_index(corpus, emb_name, args.chunk_size, args.overlap)
        for rr_name in args.rerankers:
            print(evaluate(index, queries, get_reranker(rr_name)).row())


if __name__ == "__main__":
    main()
