"""`rageval eval` runs every embedder x reranker combo and prints a markdown table.
`rageval answers` scores answers built from the retrieved chunks (correctness + faithfulness).
`rageval judges` scores the faithfulness judges themselves on answers with known labels."""

from __future__ import annotations

import argparse
import sys

from .answers import ANSWER_TABLE_HEADER, READERS, evaluate_answers
from .beir import load_beir
from .evaluate import TABLE_HEADER, build_index, evaluate, load_jsonl
from .judges import JUDGE_TABLE_HEADER, JUDGES, build_pairs, pick_threshold, score_pairs, summarize
from .rerank import get_reranker


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rageval")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval", help="run retrieval evals and print a results table")
    e.add_argument("--corpus", default="data/sample/corpus.jsonl")
    e.add_argument("--queries", default="data/sample/queries.jsonl")
    e.add_argument("--beir", metavar="DIR",
                   help="dataset in the BEIR folder layout; replaces --corpus and --queries")
    e.add_argument("--split", default="test", help="qrels split to score with --beir")
    e.add_argument("--embedders", "--retrievers", nargs="+", default=["hashing-512"],
                   help="embedder names, bm25, or hybrid:<a>+<b>")
    e.add_argument("--rerankers", nargs="+", default=["none"])
    e.add_argument("--chunk-size", type=int, default=200)
    e.add_argument("--overlap", type=int, default=40)

    a = sub.add_parser("answers", help="answer-level evals: EM/F1 and faithfulness to context")
    a.add_argument("--corpus", default="data/sample/corpus.jsonl")
    a.add_argument("--queries", default="data/sample/queries.jsonl",
                   help="jsonl rows with `query` and an `answers` list of gold strings")
    a.add_argument("--retrievers", nargs="+", default=["bm25"])
    a.add_argument("--readers", nargs="+", default=list(READERS), choices=READERS)
    a.add_argument("--k", type=int, default=5, help="chunks handed to the reader")
    a.add_argument("--threshold", type=float, default=0.8,
                   help="share of a sentence's content words one chunk must contain")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--chunk-size", type=int, default=200)
    a.add_argument("--overlap", type=int, default=40)

    j = sub.add_parser("judges", help="grade faithfulness judges on grounded vs broken answers")
    j.add_argument("--corpus", default="data/sample/corpus.jsonl")
    j.add_argument("--queries", default="data/sample/queries.jsonl",
                   help="jsonl rows with `query`, `relevant` and an `answers` list")
    j.add_argument("--dev-queries", help="held-out queries to tune each judge's threshold on")
    j.add_argument("--judges", nargs="+", default=list(JUDGES), choices=list(JUDGES))
    j.add_argument("--threshold", type=float, default=0.8, help="used without --dev-queries")
    j.add_argument("--seed", type=int, default=0)

    args = p.parse_args(argv)
    if getattr(args, "beir", None):
        data = load_beir(args.beir, args.split)
        corpus, queries = data.corpus, data.queries
        print(f"{args.beir} [{args.split}]: {len(corpus)} docs, {len(queries)} queries",
              file=sys.stderr)
        if data.missing_docs:
            print(f"warning: {len(data.missing_docs)} relevant docs are not in the corpus and "
                  "count as misses", file=sys.stderr)
        if data.unlabeled:
            print(f"warning: skipped {len(data.unlabeled)} queries with no relevant doc",
                  file=sys.stderr)
    else:
        corpus, queries = load_jsonl(args.corpus), load_jsonl(args.queries)

    if args.cmd == "answers":
        print(ANSWER_TABLE_HEADER)
        for name in args.retrievers:
            index = build_index(corpus, name, args.chunk_size, args.overlap)
            for reader in args.readers:
                result = evaluate_answers(index, queries, corpus, reader=reader, k=args.k,
                                          threshold=args.threshold, seed=args.seed)
                print(result.row())
        return

    if args.cmd == "judges":
        pairs = build_pairs(queries, corpus, args.seed)
        dev = build_pairs(load_jsonl(args.dev_queries), corpus, args.seed) \
            if args.dev_queries else None
        print(JUDGE_TABLE_HEADER)
        for name in args.judges:
            judge = JUDGES[name]
            cut = pick_threshold(score_pairs(judge, dev)) if dev else args.threshold
            for result in summarize(name, score_pairs(judge, pairs), cut):
                print(result.row())
        return

    print(TABLE_HEADER)
    for emb_name in args.embedders:
        index = build_index(corpus, emb_name, args.chunk_size, args.overlap)
        for rr_name in args.rerankers:
            print(evaluate(index, queries, get_reranker(rr_name)).row())


if __name__ == "__main__":
    main()
