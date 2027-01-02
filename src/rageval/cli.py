"""`rageval eval` runs every embedder x reranker combo and prints a markdown table.
`rageval answers` scores answers built from the retrieved chunks (correctness + faithfulness),
by a no-model baseline reader or by an LLM (`--readers llm`).
`rageval judges` scores the faithfulness judges themselves on answers with known labels."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .answers import ANSWER_TABLE_HEADER, READERS, evaluate_answers
from .beir import load_beir
from .evaluate import (
    COST_HEADER,
    METRICS,
    TABLE_HEADER,
    build_index,
    build_index_with_cost,
    cost_row,
    evaluate,
    load_jsonl,
)
from .judges import (
    JUDGE_TABLE_HEADER,
    JUDGES,
    build_pairs,
    pick_threshold,
    sample_pairs,
    score_pairs,
    summarize,
)
from .llm import EndpointError
from .llm_judge import LLMJudge
from .llm_reader import LLMReader
from .regress import GATE_HEADER, check_against, fingerprint, gate_row, load_run, save_run
from .rerank import get_reranker
from .slices import overlap_slices, per_query_rows, slice_table
from .stats import COMPARE_HEADER, compare_paired, compare_row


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
                   help="embedder names, bm25, bm25-rm3 (query expansion; @fb=10,terms=10,orig=0.5 to tune), or hybrid:<a>+<b>")
    e.add_argument("--rerankers", nargs="+", default=["none"])
    e.add_argument("--candidates", type=int, default=50,
                   help="hits retrieved per query, before reranking")
    e.add_argument("--rerank-depth", type=int, nargs="+", metavar="N",
                   help="rescore only the top N candidates; several values sweep the depth")
    e.add_argument("--chunk-size", type=int, default=200)
    e.add_argument("--overlap", type=int, default=40)
    e.add_argument("--compare", choices=METRICS, metavar="METRIC",
                   help="after the table, test every config against the first one on METRIC "
                        f"({', '.join(METRICS)}): paired randomization p-value, 95%% bootstrap CI")
    e.add_argument("--resamples", type=int, default=10_000,
                   help="random sign flips and bootstrap resamples for --compare")
    e.add_argument("--seed", type=int, default=0, help="seed for --compare")
    e.add_argument("--cost", action="store_true",
                   help="after the table, print what each config costs: index build time and "
                        "memory, p50/p95/p99 search latency and queries/s")

    e.add_argument("--slice-by", choices=["overlap"],
                   help="also break a metric down by query-vs-answer lexical overlap terciles "
                        "(share of query words found in its relevant docs)")
    e.add_argument("--slice-metric", choices=METRICS, default="recall@10",
                   help="metric for --slice-by (default recall@10)")
    e.add_argument("--per-query", metavar="FILE",
                   help="write one jsonl row per query: every config's scores and the rank of "
                        "its first relevant doc (plus overlap and slice with --slice-by)")
    e.add_argument("--save", metavar="FILE",
                   help="write every config's metrics and per-query scores to FILE (JSON)")
    e.add_argument("--baseline", metavar="FILE",
                   help="regression gate: compare with a run saved by --save and exit 1 if a "
                        "gated metric dropped by more than --max-drop with p < --alpha")
    e.add_argument("--gate-metrics", nargs="+", choices=METRICS, default=["recall@10", "ndcg@10"],
                   metavar="METRIC", help=f"metrics --baseline checks (from {', '.join(METRICS)})")
    e.add_argument("--max-drop", type=float, default=0.01,
                   help="smallest drop in a gated metric that fails --baseline (default 0.01)")
    e.add_argument("--alpha", type=float, default=0.05,
                   help="significance level for --baseline (paired randomization test)")

    a = sub.add_parser("answers", help="answer-level evals: EM/F1 and faithfulness to context")
    a.add_argument("--corpus", default="data/sample/corpus.jsonl")
    a.add_argument("--queries", default="data/sample/queries.jsonl",
                   help="jsonl rows with `query` and an `answers` list of gold strings")
    a.add_argument("--retrievers", nargs="+", default=["bm25"])
    a.add_argument("--readers", nargs="+", default=list(READERS), choices=[*READERS, "llm"],
                   help="llm needs --llm-model; its API key is read from RAGEVAL_LLM_API_KEY")
    a.add_argument("--k", type=int, default=5, help="chunks handed to the reader")
    a.add_argument("--threshold", type=float, default=0.8,
                   help="share of a sentence's content words one chunk must contain")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--chunk-size", type=int, default=200)
    a.add_argument("--overlap", type=int, default=40)
    a.add_argument("--max-queries", type=int, metavar="N",
                   help="score only the first N queries (an LLM reader makes 1 call per query)")
    _add_llm_args(a, max_tokens=256)

    j = sub.add_parser("judges", help="grade faithfulness judges on grounded vs broken answers")
    j.add_argument("--corpus", default="data/sample/corpus.jsonl")
    j.add_argument("--queries", default="data/sample/queries.jsonl",
                   help="jsonl rows with `query`, `relevant` and an `answers` list")
    j.add_argument("--dev-queries", help="held-out queries to tune each judge's threshold on")
    j.add_argument("--judges", nargs="+", default=list(JUDGES), choices=[*JUDGES, "llm"],
                   help="llm needs --llm-model; its API key is read from RAGEVAL_LLM_API_KEY")
    j.add_argument("--threshold", type=float, default=0.8, help="used without --dev-queries")
    j.add_argument("--seed", type=int, default=0)
    j.add_argument("--max-pairs", type=int, metavar="N",
                   help="judge at most N random pairs of each kind (an LLM makes 2 calls per pair)")
    _add_llm_args(j, max_tokens=512)

    args = p.parse_args(argv)
    if args.cmd == "answers":
        if "llm" in args.readers and not args.llm_model:
            p.error("--readers llm needs --llm-model")
        if args.max_queries is not None and args.max_queries < 1:
            p.error("--max-queries must be at least 1")
    if args.cmd == "judges":
        if "llm" in args.judges and not args.llm_model:
            p.error("--judges llm needs --llm-model")
        if args.max_pairs is not None and args.max_pairs < 1:
            p.error("--max-pairs must be at least 1")
    if args.cmd == "eval":
        if args.candidates < 1:
            p.error("--candidates must be at least 1")
        if any(d < 1 for d in args.rerank_depth or ()):
            p.error("--rerank-depth must be at least 1")
        if any(d > args.candidates for d in args.rerank_depth or ()):
            p.error("--rerank-depth can't exceed --candidates: there is nothing below to rescore")
        if args.resamples < 100:
            p.error("--resamples must be at least 100")
        if args.max_drop < 0:
            p.error("--max-drop can't be negative")
        if not 0 < args.alpha < 1:
            p.error("--alpha must be between 0 and 1")
        baseline = None
        if args.baseline:
            try:
                baseline = load_run(args.baseline)
            except (OSError, ValueError) as e:
                p.error(f"--baseline: {e}")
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
        _run_answers(args, corpus, queries[:args.max_queries])
        return

    if args.cmd == "judges":
        _run_judges(args, corpus, queries)
        return

    slices = None
    if args.slice_by:
        try:
            slices = overlap_slices(queries, corpus)
        except ValueError as e:
            sys.exit(f"error: --slice-by: {e}")

    print(TABLE_HEADER)
    results, costs = [], []
    for emb_name in args.embedders:
        index, build_cost = build_index_with_cost(corpus, emb_name, args.chunk_size,
                                                  args.overlap, memory=args.cost)
        for rr_name in args.rerankers:
            depths = [None] if rr_name in ("", "none") else (args.rerank_depth or [None])
            for depth in depths:
                result = evaluate(index, queries, get_reranker(rr_name, depth), args.candidates)
                results.append(result)
                costs.append(build_cost)
                print(result.row())
                if result.rerank_pairs:
                    print(f"{result.config}: {result.rerank_pairs:.1f} reranker pairs per query",
                          file=sys.stderr)

    if args.cost:
        print()
        print(COST_HEADER)
        for result, build_cost in zip(results, costs, strict=True):
            print(cost_row(result, build_cost))
        print(f"\nlatency: {len(queries):,} queries one at a time, retrieval of "
              f"{args.candidates} candidates plus reranking, query embedding included. "
              "memory: Python heap held by the built index (tracemalloc).")

    if slices is not None:
        print()
        print(slice_table(results, slices, args.slice_metric))
        print(f"\noverlap: share of a query's distinct content words found in its relevant docs;"
              f" slices cut at {slices.cuts[0]:.2f} and {slices.cuts[1]:.2f} (ties stay together)",
              file=sys.stderr)

    if args.per_query:
        try:
            with open(args.per_query, "w", encoding="utf8") as f:
                rows = per_query_rows(queries, results, slices)
                f.writelines(json.dumps(row) + "\n" for row in rows)
        except OSError as e:
            sys.exit(f"error: --per-query: {e}")
        print(f"wrote {len(queries)} per-query rows to {args.per_query}", file=sys.stderr)

    if args.compare:
        _print_comparisons(results, args.compare, args.resamples, args.seed)

    if args.save or baseline:
        setup = {"corpus": args.beir or args.corpus, "queries": args.beir or args.queries,
                 "split": args.split if args.beir else None, "chunk_size": args.chunk_size,
                 "overlap": args.overlap, "candidates": args.candidates}
        fp = fingerprint(corpus, queries, chunk_size=args.chunk_size, overlap=args.overlap,
                         candidates=args.candidates)
        if args.save:
            try:
                save_run(args.save, results, fp, setup)
            except ValueError as e:
                sys.exit(f"error: --save: {e}")
            print(f"saved {len(results)} configs to {args.save} (fingerprint {fp})",
                  file=sys.stderr)
        if baseline:
            _run_gate(args, baseline, results, fp)

def _add_llm_args(parser: argparse.ArgumentParser, max_tokens: int) -> None:
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-base-url", default="http://localhost:11434/v1",
                        help="any OpenAI-compatible endpoint (default: a local Ollama)")
    parser.add_argument("--llm-cache", metavar="FILE",
                        help="jsonl of replies, reused on the next run")
    parser.add_argument("--llm-max-tokens", type=int, default=max_tokens,
                        help="raise for reasoning models")
    parser.add_argument("--llm-price", type=float, nargs=2, metavar=("IN", "OUT"),
                        help="USD per million prompt and completion tokens, to report the cost")


def _run_answers(args: argparse.Namespace, corpus: list[dict], queries: list[dict]) -> None:
    llm = None
    if "llm" in args.readers:
        llm = LLMReader(args.llm_model, args.llm_base_url, os.environ.get("RAGEVAL_LLM_API_KEY"),
                        cache=args.llm_cache, max_tokens=args.llm_max_tokens)
    print(ANSWER_TABLE_HEADER)
    for name in args.retrievers:
        index = build_index(corpus, name, args.chunk_size, args.overlap)
        for reader in args.readers:
            try:
                result = evaluate_answers(index, queries, corpus,
                                          reader=llm if reader == "llm" else reader, k=args.k,
                                          threshold=args.threshold, seed=args.seed)
            except EndpointError as e:
                hint = "; rerun to resume from the cache" if args.llm_cache else ""
                sys.exit(f"error: {e}{hint}")
            print(result.row())
            if reader == "llm":
                print(f"{result.config}: abstained on {result.abstained:.3f} of "
                      f"{result.n_queries} queries", file=sys.stderr)
                if result.unparseable:
                    print(f"warning: {result.config}: {result.unparseable} replies never parsed; "
                          "scored wrong and left out of faithfulness", file=sys.stderr)
    if llm:
        print(f"{llm.model}: {llm.usage.summary(args.llm_price)}", file=sys.stderr)


def _run_judges(args: argparse.Namespace, corpus: list[dict], queries: list[dict]) -> None:
    def load_pairs(rows: list[dict]):
        pairs = build_pairs(rows, corpus, args.seed)
        return sample_pairs(pairs, args.max_pairs, args.seed) if args.max_pairs else pairs

    pairs = load_pairs(queries)
    dev = load_pairs(load_jsonl(args.dev_queries)) if args.dev_queries else None
    print(JUDGE_TABLE_HEADER)
    for name in args.judges:
        llm = None
        if name == "llm":
            llm = LLMJudge(args.llm_model, args.llm_base_url, os.environ.get("RAGEVAL_LLM_API_KEY"),
                           cache=args.llm_cache, max_tokens=args.llm_max_tokens)
        judge, label = llm or JUDGES[name], args.llm_model if llm else name
        skipped, dev_skipped = [], []
        try:
            cut = pick_threshold(score_pairs(judge, dev, dev_skipped)) if dev else args.threshold
            scored = score_pairs(judge, pairs, skipped)
        except EndpointError as e:
            hint = "; rerun to resume from the cache" if args.llm_cache else ""
            sys.exit(f"error: {e}{hint}")
        except ValueError as e:  # every dev pair was skipped, so there is nothing to tune on
            sys.exit(f"error: {label}: no threshold from --dev-queries: {e}")
        for result in summarize(label, scored, cut):
            print(result.row())
        if llm:
            print(f"{label}: {llm.usage.summary(args.llm_price)}", file=sys.stderr)
        for split, lost in (("dev", dev_skipped), ("test", skipped)):
            if lost:
                print(f"warning: {label} gave no valid score on {len(lost)} {split} pairs; they "
                      "are left out of the table", file=sys.stderr)


def _run_gate(args: argparse.Namespace, baseline: dict, results: list, fp: str) -> None:
    """Print the regression table; exit 1 if anything regressed or went missing."""
    try:
        checks = check_against(baseline, results, fp, tuple(args.gate_metrics), args.max_drop,
                               args.alpha, args.resamples, args.seed)
    except ValueError as e:
        sys.exit(f"error: --baseline: {e}")
    print()
    print(GATE_HEADER)
    for c in checks:
        print(gate_row(c))
    failed = [c for c in checks if c.failed]
    if failed:
        print(f"\nregression gate FAILED: {len(failed)} of {len(checks)} checks (drop > "
              f"{args.max_drop} with p < {args.alpha}, or config missing)", file=sys.stderr)
        sys.exit(1)
    print(f"\nregression gate passed: {len(checks)} checks", file=sys.stderr)


def _print_comparisons(results: list, metric: str, resamples: int, seed: int) -> None:
    """Every config against the first one, paired over the same queries."""
    if len(results) < 2:
        print("--compare needs at least two configs (more --embedders or --rerankers)",
              file=sys.stderr)
        return
    base = results[0]
    print()
    print(COMPARE_HEADER.format(metric=metric))
    for r in results[1:]:
        c = compare_paired(base.per_query[metric], r.per_query[metric], resamples, seed)
        print(compare_row(r.config, base.config, c))
    print(f"\n* p < 0.05 (paired randomization test, {resamples:,} sign flips; exact when 16 "
          "or fewer queries differ). CI: paired bootstrap over queries.")


if __name__ == "__main__":
    main()
