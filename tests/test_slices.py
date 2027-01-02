"""Metrics sliced by query-vs-answer lexical overlap, and the per-query dump."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from rageval.cli import main
from rageval.evaluate import build_index, evaluate, load_jsonl
from rageval.slices import (
    lexical_overlap,
    overlap_slices,
    per_query_rows,
    slice_metric,
    slice_table,
)

DATA = Path(__file__).parent.parent / "data"


@dataclass
class _Result:  # the two fields slicing reads from an EvalResult
    config: str
    per_query: dict = field(default_factory=dict)


def test_overlap_counts_distinct_content_words():
    # content words: river, raise, bluff (stopwords "the", "a" dropped, "river" counted once)
    assert lexical_overlap("The river river raise, a bluff?", ["a river card", "raise"]) == 2 / 3
    assert lexical_overlap("River", ["RIVER!"]) == 1.0
    assert lexical_overlap("turn", ["river"]) == 0.0
    assert lexical_overlap("the a of", ["anything"]) == 0.0  # no content words at all


def _corpus_and_queries(overlaps):
    """One doc holding words w0..w9; query i uses round(overlap*10) of them plus filler."""
    corpus = [{"id": "d", "text": " ".join(f"w{j}" for j in range(10))}]
    queries = []
    for i, o in enumerate(overlaps):
        hit = round(o * 10)
        words = [f"w{j}" for j in range(hit)] + [f"x{i}y{j}" for j in range(10 - hit)]
        queries.append({"query": " ".join(words), "relevant": ["d"]})
    return corpus, queries


def test_terciles_are_even_without_ties():
    corpus, queries = _corpus_and_queries([0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6])
    s = overlap_slices(queries, corpus)
    assert s.overlap == pytest.approx([0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6])
    assert s.cuts == pytest.approx((0.3, 0.6))
    assert [len(s.indices(n)) for n in ("low", "mid", "high")] == [3, 3, 3]
    assert s.labels[:3] == ["high", "low", "mid"]
    assert s.range("low") == pytest.approx((0.1, 0.3))


def test_ties_stay_in_one_slice():
    corpus, queries = _corpus_and_queries([0.5] * 5 + [0.9])
    s = overlap_slices(queries, corpus)
    assert s.labels == ["low"] * 5 + ["high"]
    assert s.indices("mid") == [] and s.range("mid") is None


def test_slicing_errors():
    corpus, queries = _corpus_and_queries([0.5])
    with pytest.raises(ValueError, match="not in the corpus"):
        overlap_slices([{"query": "w1", "relevant": ["nope"]}], corpus)
    with pytest.raises(ValueError, match="no queries"):
        overlap_slices([], corpus)
    s = overlap_slices(queries, corpus)
    with pytest.raises(ValueError, match="2 scores for 1 queries"):
        slice_metric([1.0, 0.0], s)


def test_slice_metric_and_table():
    corpus, queries = _corpus_and_queries([0.1, 0.2, 0.5, 0.6, 0.8, 0.9])
    s = overlap_slices(queries, corpus)
    r = _Result("bm25", {"recall@10": [0.0, 1.0, 1.0, 1.0, 0.5, 1.0]})
    assert slice_metric(r.per_query["recall@10"], s) == {"low": 0.5, "mid": 1.0, "high": 0.75}
    table = slice_table([r], s, "recall@10").splitlines()
    assert table[0].startswith("| config (recall@10) | low overlap (n=2, 0.10-0.20)")
    assert table[2] == "| bm25 | 0.500 | 1.000 | 0.750 |"


def test_empty_slice_prints_a_dash():
    corpus, queries = _corpus_and_queries([0.5, 0.5, 0.9])
    s = overlap_slices(queries, corpus)
    table = slice_table([_Result("x", {"mrr": [1.0, 0.0, 1.0]})], s, "mrr")
    assert "mid overlap (n=0, empty)" in table and "| x | 0.500 | - | 1.000 |" in table


def test_slices_agree_with_the_overall_mean_on_a_real_eval():
    poker = DATA / "poker-heuristics"
    corpus, queries = load_jsonl(poker / "corpus.jsonl"), load_jsonl(poker / "queries.jsonl")
    result = evaluate(build_index(corpus, "bm25", 400, 0), queries)
    s = overlap_slices(queries, corpus)
    means = slice_metric(result.per_query["recall@10"], s)
    sizes = {n: len(s.indices(n)) for n in means}
    assert sum(sizes.values()) == len(queries)
    weighted = sum(means[n] * sizes[n] for n in means if sizes[n]) / len(queries)
    assert weighted == pytest.approx(result.recall_at_10)


def test_per_query_rows_rank_comes_from_mrr():
    corpus, queries = _corpus_and_queries([0.2, 0.8])
    s = overlap_slices(queries, corpus)
    r = _Result("c", {"mrr": [0.25, 0.0], "recall@10": [1.0, 0.0]})
    rows = per_query_rows(queries, [r], s)
    assert rows[0]["configs"]["c"] == {"mrr": 0.25, "recall@10": 1.0, "rank": 4}
    assert rows[1]["configs"]["c"]["rank"] is None
    assert (rows[0]["slice"], rows[1]["slice"]) == ("low", "mid")  # 2 queries: no high
    assert "overlap" not in per_query_rows(queries, [r], None)[0]


def test_cli_slice_and_per_query(tmp_path, capsys):
    out_file = tmp_path / "pq.jsonl"
    main(["eval", "--corpus", str(DATA / "sample" / "corpus.jsonl"),
          "--queries", str(DATA / "sample" / "queries.jsonl"), "--retrievers", "bm25",
          "hashing-512", "--slice-by", "overlap", "--slice-metric", "mrr",
          "--per-query", str(out_file)])
    out = capsys.readouterr().out
    assert "| config (mrr) | low overlap" in out
    rows = [json.loads(line) for line in out_file.read_text().splitlines()]
    n = len(load_jsonl(DATA / "sample" / "queries.jsonl"))
    assert len(rows) == n
    assert set(rows[0]["configs"]) == {"bm25 + none", "hashing-512 + none"}
    assert rows[0]["slice"] in ("low", "mid", "high")


def test_cli_per_query_without_slices(tmp_path):
    out_file = tmp_path / "pq.jsonl"
    main(["eval", "--corpus", str(DATA / "sample" / "corpus.jsonl"),
          "--queries", str(DATA / "sample" / "queries.jsonl"), "--per-query", str(out_file)])
    row = json.loads(out_file.read_text().splitlines()[0])
    assert "slice" not in row and "rank" in row["configs"]["hashing-512 + none"]


def test_cli_slice_reports_a_missing_doc(tmp_path):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(json.dumps({"id": "a", "text": "river"}) + "\n")
    queries = tmp_path / "q.jsonl"
    queries.write_text(json.dumps({"query": "river", "relevant": ["b"]}) + "\n")
    with pytest.raises(SystemExit, match="--slice-by: query 0: relevant doc 'b'"):
        main(["eval", "--corpus", str(corpus), "--queries", str(queries), "--retrievers", "bm25",
              "--slice-by", "overlap"])


def test_cli_per_query_unwritable_path(tmp_path):
    with pytest.raises(SystemExit, match="--per-query"):
        main(["eval", "--corpus", str(DATA / "sample" / "corpus.jsonl"),
              "--queries", str(DATA / "sample" / "queries.jsonl"),
              "--per-query", str(tmp_path / "no" / "such" / "dir.jsonl")])
