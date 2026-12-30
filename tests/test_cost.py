"""`rageval eval --cost`: build time, index memory and latency percentiles per config."""

import gzip
from pathlib import Path

import numpy as np
import pytest

from rageval import embed
from rageval.cli import main
from rageval.evaluate import (
    BuildCost,
    EvalResult,
    build_index,
    build_index_with_cost,
    cost_row,
    evaluate,
    load_jsonl,
    percentile,
)

DATA = Path(__file__).parent.parent / "data" / "sample"


def test_percentile_is_nearest_rank():
    vals = [float(v) for v in range(1, 101)]  # 1..100
    assert percentile(vals, 50) == 50.0
    assert percentile(vals, 95) == 95.0
    assert percentile(vals, 99) == 99.0  # second worst, not a blend of 99 and 100
    assert percentile(vals, 100) == 100.0
    assert percentile([3.0, 1.0, 2.0], 50) == 2.0  # order of input does not matter
    assert percentile([7.0], 99) == 7.0
    assert percentile([], 95) == 0.0
    assert percentile([1.0, 2.0], 1) == 1.0
    with pytest.raises(ValueError):
        percentile(vals, 0)
    with pytest.raises(ValueError):
        percentile(vals, 101)


def test_eval_reports_tail_latency_and_throughput():
    corpus, queries = load_jsonl(DATA / "corpus.jsonl"), load_jsonl(DATA / "queries.jsonl")
    r = evaluate(build_index(corpus, "bm25", 50, 10), queries)
    assert 0 < r.p50_ms <= r.p95_ms <= r.p99_ms
    assert r.queries_per_s > 0


def _corpus(n_docs: int) -> list[dict]:
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(500)]
    return [{"id": f"d{i}", "text": " ".join(rng.choice(words, 120))} for i in range(n_docs)]


def test_build_cost_counts_chunks_and_memory_grows_with_corpus():
    small, cost_small = build_index_with_cost(_corpus(20), "hashing-512", 50, 0, memory=True)
    big, cost_big = build_index_with_cost(_corpus(80), "hashing-512", 50, 0, memory=True)
    assert cost_small.chunks == len(small) == 20 * 3  # 120 words in 50-word chunks
    assert cost_big.chunks == len(big) == 80 * 3
    assert cost_small.build_s > 0
    # 240 float32 vectors of 512 dims alone are 480 KiB
    assert cost_big.memory_bytes >= 240 * 512 * 4
    assert cost_big.memory_bytes > 3 * cost_small.memory_bytes
    _, untraced = build_index_with_cost(_corpus(20), "bm25", 50, 0)
    assert untraced.memory_bytes is None


def test_build_cost_leaves_tracemalloc_as_it_found_it():
    import tracemalloc

    build_index_with_cost(_corpus(5), "bm25", 50, 0, memory=True)
    assert not tracemalloc.is_tracing()
    tracemalloc.start()
    try:
        _, cost = build_index_with_cost(_corpus(5), "bm25", 50, 0, memory=True)
        assert tracemalloc.is_tracing() and cost.memory_bytes > 0
    finally:
        tracemalloc.stop()


@pytest.fixture
def tiny_glove(tmp_path, monkeypatch):
    path = tmp_path / "glove.gz"
    with gzip.open(path, "wt", encoding="utf8") as f:
        for i, w in enumerate(["red", "blue", "car", "boat", "river"]):
            f.write(w + " " + " ".join(str((i + j) % 3 - 1) for j in range(4)) + "\n")
    monkeypatch.setenv("RAGEVAL_GLOVE", str(path))
    monkeypatch.setattr(embed, "_LOADED", {})
    return path


def test_glove_loads_once_per_process_and_load_time_is_separate(tiny_glove, monkeypatch):
    loads = []
    real = embed.GloveEmbedder.__init__

    def counting(self, *a, **kw):
        loads.append(1)
        real(self, *a, **kw)

    monkeypatch.setattr(embed.GloveEmbedder, "__init__", counting)
    corpus = [{"id": "a", "text": "red car"}, {"id": "b", "text": "blue boat river"}]
    _, first = build_index_with_cost(corpus, "glove-4", 50, 0, memory=True)
    _, second = build_index_with_cost(corpus, "hybrid:bm25+glove-4", 50, 0)
    assert len(loads) == 1  # the memory twin and the hybrid reuse the loaded vectors
    assert embed.get_embedder("glove-4") is embed.get_embedder("glove-4")
    assert first.load_s >= 0 and first.chunks == 2 and second.chunks == 2


def test_glove_cache_follows_the_configured_file(tiny_glove, tmp_path, monkeypatch):
    a = embed.get_embedder("glove-4")
    other = tmp_path / "other.gz"
    other.write_bytes(tiny_glove.read_bytes())
    monkeypatch.setenv("RAGEVAL_GLOVE", str(other))
    assert embed.get_embedder("glove-4") is not a


def test_cost_row_marks_unmeasured_memory():
    r = EvalResult("pgvector + none", 10, 1, 1, 1, 1, p50_ms=1.234, p95_ms=2.5, p99_ms=3.0,
                   queries_per_s=1234.4)
    row = cost_row(r, BuildCost(chunks=2076, build_s=1.5, load_s=0.25))
    assert row == "| pgvector + none | 2,076 | 0.25 | 1.50 | - | 1.23 | 2.50 | 3.00 | 1,234 |"
    row = cost_row(r, BuildCost(chunks=1, build_s=0, memory_bytes=3 * 2**20))
    assert "| 3.0 |" in row


def test_cli_cost_table(capsys):
    main(["eval", "--corpus", str(DATA / "corpus.jsonl"), "--queries", str(DATA / "queries.jsonl"),
          "--retrievers", "bm25", "hashing-512", "--cost"])
    out = capsys.readouterr().out
    table = out.split("| config | chunks |")[1]
    assert "index memory (MB)" in table and "p99 (ms)" in table
    assert "| bm25 + none |" in table and "| hashing-512 + none |" in table


def test_cli_without_cost_has_no_cost_table(capsys):
    main(["eval", "--corpus", str(DATA / "corpus.jsonl"), "--queries", str(DATA / "queries.jsonl")])
    assert "index memory" not in capsys.readouterr().out
