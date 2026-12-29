"""Paired significance tests: exact small cases, calibration under the null, power, the CLI."""

import itertools
from pathlib import Path

import numpy as np
import pytest

from rageval.cli import main
from rageval.embed import HashingEmbedder
from rageval.evaluate import METRICS, build_index, evaluate, load_jsonl
from rageval.stats import compare_paired, compare_row

DATA = Path(__file__).parent.parent / "data" / "sample"


def brute_force_p(d):
    """Two-sided sign-flip p-value by listing every assignment, written independently."""
    d = [x for x in d if x != 0]
    obs = abs(sum(d)) / len(d)
    flips = list(itertools.product((1, -1), repeat=len(d)))
    return sum(abs(sum(s * x for s, x in zip(f, d))) / len(d) >= obs - 1e-12
               for f in flips) / len(flips)


def test_identical_scores_are_not_significant():
    c = compare_paired([0.5, 1.0, 0.0, 0.25], [0.5, 1.0, 0.0, 0.25])
    assert (c.p_value, c.diff, c.ci_low, c.ci_high) == (1.0, 0.0, 0.0, 0.0)
    assert (c.wins, c.losses, c.ties) == (0, 0, 4)


def test_exact_p_all_one_direction():
    # 5 queries all improve by 1: only the all-plus and all-minus flips reach |mean| = 1
    c = compare_paired([0] * 5, [1] * 5)
    assert c.exact and c.p_value == pytest.approx(2 / 32)
    assert (c.wins, c.losses, c.ties) == (5, 0, 0)


@pytest.mark.parametrize("seed", range(5))
def test_exact_p_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, 14).astype(float)
    b = rng.random(14).round(2)
    c = compare_paired(a, b)
    assert c.exact
    assert c.p_value == pytest.approx(brute_force_p(list(b - a)))


def test_monte_carlo_p_agrees_with_exact_on_the_same_data():
    rng = np.random.default_rng(7)
    d = rng.normal(0.15, 1.0, 16)  # 16 non-zero: still exact
    exact = compare_paired(np.zeros(16), d).p_value
    # 17 differences forces the random path; the extra query is a tiny one so p barely moves
    mc = compare_paired(np.zeros(17), np.append(d, 1e-9), n_resamples=40_000).p_value
    assert abs(mc - exact) < 0.01


def test_ties_do_not_count_toward_the_test():
    # ties have no sign to flip: padding with ties keeps the exact p-value unchanged
    base = compare_paired([0, 0, 0], [1, 1, 0.5])
    padded = compare_paired([0, 0, 0] + [1] * 50, [1, 1, 0.5] + [1] * 50)
    assert padded.exact and padded.p_value == pytest.approx(base.p_value)


def test_false_positive_rate_under_the_null():
    """Same distribution for both configs: about 5% of comparisons should come out p < 0.05."""
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(200):
        a = (rng.random(60) < 0.6).astype(float)
        b = (rng.random(60) < 0.6).astype(float)
        hits += compare_paired(a, b, n_resamples=1000, seed=int(rng.integers(1e9))).significant()
    assert 2 <= hits <= 20  # 5% of 200 = 10; binomial 99.9% range is roughly 2..21


def test_real_gap_is_detected_and_ci_covers_it():
    rng = np.random.default_rng(1)
    a = (rng.random(500) < 0.6).astype(float)
    b = np.where(rng.random(500) < 0.1, 1.0, a)  # b fixes ~10% of queries, never breaks one
    c = compare_paired(a, b)
    assert c.p_value < 0.001 and c.significant()
    assert c.ci_low > 0 and c.ci_low <= c.diff <= c.ci_high
    assert c.losses == 0


def test_bootstrap_ci_coverage():
    """A 95% interval should contain the true mean difference about 95% of the time."""
    rng = np.random.default_rng(3)
    covered = 0
    for _ in range(150):
        d = rng.normal(0.2, 1.0, 80)
        c = compare_paired(np.zeros(80), d, n_resamples=1000, seed=int(rng.integers(1e9)))
        covered += c.ci_low <= 0.2 <= c.ci_high
    assert 0.88 <= covered / 150 <= 0.99


def test_seeded_results_repeat():
    rng = np.random.default_rng(5)
    a, b = rng.random(100), rng.random(100)
    assert compare_paired(a, b, seed=3) == compare_paired(a, b, seed=3)


@pytest.mark.parametrize("a, b", [([1, 2], [1]), ([], []), ([[1, 2]], [[1, 2]]),
                                  ([1, float("nan")], [1, 2])])
def test_bad_inputs(a, b):
    with pytest.raises(ValueError):
        compare_paired(a, b)


def test_too_few_resamples():
    with pytest.raises(ValueError, match="n_resamples"):
        compare_paired([0, 1], [1, 1], n_resamples=10)


def test_row_marks_significance():
    sig = compare_row("b", "a", compare_paired([0] * 30, [1] * 30))
    assert "+1.000 *" in sig and "<0.0001" in sig and "30 / 0 / 0" in sig
    flat = compare_row("b", "a", compare_paired([0, 1], [1, 0]))
    assert " *" not in flat


def test_evaluate_keeps_per_query_scores_that_average_to_the_table():
    corpus, queries = load_jsonl(DATA / "corpus.jsonl"), load_jsonl(DATA / "queries.jsonl")
    r = evaluate(build_index(corpus, HashingEmbedder(512), size=50, overlap=10), queries)
    assert set(r.per_query) == set(METRICS)
    assert all(len(v) == len(queries) for v in r.per_query.values())
    assert np.mean(r.per_query["recall@5"]) == pytest.approx(r.recall_at_5)
    assert np.mean(r.per_query["mrr"]) == pytest.approx(r.mrr)
    assert np.mean(r.per_query["ndcg@10"]) == pytest.approx(r.ndcg_at_10)


def test_cli_compare_table(capsys):
    main(["eval", "--corpus", str(DATA / "corpus.jsonl"), "--queries", str(DATA / "queries.jsonl"),
          "--embedders", "bm25", "hashing-512", "--compare", "mrr"])
    out = capsys.readouterr().out
    assert "| hashing-512 + none | bm25 + none | " in out
    assert "wins / losses / ties" in out


def test_cli_compare_needs_two_configs(capsys):
    main(["eval", "--corpus", str(DATA / "corpus.jsonl"), "--queries", str(DATA / "queries.jsonl"),
          "--compare", "mrr"])
    assert "needs at least two configs" in capsys.readouterr().err


def test_cli_rejects_tiny_resamples():
    with pytest.raises(SystemExit):
        main(["eval", "--compare", "mrr", "--resamples", "5"])


def test_weighted_hybrid_specs():
    from rageval.evaluate import make_index

    idx = make_index("hybrid:bm25+hashing-64@score=0.85")
    assert (idx.fusion, idx.weight) == ("score", 0.85)
    assert make_index("hybrid:bm25+hashing-64@rrf=0").weight == 0.0
    assert make_index("hybrid:bm25+hashing-64").weight == 0.5
    for bad in ("hybrid:bm25", "hybrid:bm25+", "hybrid:bm25+hashing-64@score",
                "hybrid:bm25+hashing-64@score=1.5", "hybrid:bm25+hashing-64@mean=0.5",
                "hybrid:bm25+hashing-64@rrf=x"):
        with pytest.raises(ValueError):
            make_index(bad)
