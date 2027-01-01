"""The regression gate: --save a run, then --baseline fails only on real, significant drops."""

import json
from pathlib import Path

import pytest

from rageval.cli import main
from rageval.evaluate import METRICS, EvalResult
from rageval.regress import check_against, fingerprint, load_run, save_run

POKER = Path(__file__).parent.parent / "data" / "poker-heuristics"
ARGS = ["eval", "--corpus", str(POKER / "corpus.jsonl"), "--queries",
        str(POKER / "queries.jsonl"), "--chunk-size", "400", "--overlap", "0",
        "--resamples", "1000"]


def _result(config: str, scores: list[float]) -> EvalResult:
    n = len(scores)
    return EvalResult(config, n, *(sum(scores) / n,) * 4, p50_ms=0.1,
                      per_query={m: list(scores) for m in METRICS})


def _saved(tmp_path, results, fp="abc"):
    path = tmp_path / "run.json"
    save_run(path, results, fp, {"note": "test"})
    return load_run(path)


def test_fingerprint_tracks_content_order_and_params():
    corpus, queries = [{"id": "a", "text": "x"}], [{"query": "q", "relevant": ["a"]}, {"query": "r", "relevant": ["a"]}]
    base = fingerprint(corpus, queries, chunk_size=200)
    assert base == fingerprint(corpus, queries, chunk_size=200)
    assert base != fingerprint(corpus, queries[::-1], chunk_size=200)
    assert base != fingerprint(corpus, queries, chunk_size=201)
    assert base != fingerprint([{"id": "a", "text": "y"}], queries, chunk_size=200)


def test_identical_run_passes(tmp_path):
    scores = [1.0, 0.0] * 50
    baseline = _saved(tmp_path, [_result("bm25", scores)])
    checks = check_against(baseline, [_result("bm25", scores)], "abc")
    assert [c.status for c in checks] == ["ok", "ok"]
    assert all(c.diff == 0 for c in checks)


def test_significant_drop_fails_and_small_or_noisy_ones_do_not(tmp_path):
    before = [1.0] * 100
    baseline = _saved(tmp_path, [_result("bm25", before)])
    big = [0.0] * 20 + [1.0] * 80  # -0.20, 20 losses and no wins
    (c, _) = check_against(baseline, [_result("bm25", big)], "abc", resamples=1000)
    assert c.status == "regressed" and c.failed and c.losses == 20 and c.p_value < 0.05
    tiny = [0.0] + [1.0] * 99  # -0.01, not more than max_drop, and p = 1 for one flip
    (c, _) = check_against(baseline, [_result("bm25", tiny)], "abc", resamples=1000)
    assert c.status == "ok"
    # a drop bigger than max_drop that is only noise: 6 losses against 4 wins
    mixed_before = [1.0] * 6 + [0.0] * 4 + [0.5] * 40
    mixed_now = [0.0] * 6 + [1.0] * 4 + [0.5] * 40
    baseline = _saved(tmp_path, [_result("x", mixed_before)])
    (c, _) = check_against(baseline, [_result("x", mixed_now)], "abc", max_drop=0.01)
    assert c.diff < -0.01 and c.status == "ok" and c.p_value > 0.05


def test_improvement_is_reported_not_failed(tmp_path):
    baseline = _saved(tmp_path, [_result("bm25", [0.0] * 100)])
    (c, _) = check_against(baseline, [_result("bm25", [1.0] * 30 + [0.0] * 70)], "abc",
                           resamples=1000)
    assert c.status == "improved" and not c.failed


def test_missing_config_fails_and_new_config_is_ignored(tmp_path):
    baseline = _saved(tmp_path, [_result("bm25", [1.0] * 10), _result("dense", [1.0] * 10)])
    checks = check_against(baseline, [_result("bm25", [1.0] * 10), _result("new", [0.0] * 10)],
                           "abc", metrics=("mrr",))
    assert {(c.config, c.status) for c in checks} == {("bm25", "ok"), ("dense", "missing")}


def test_refuses_a_baseline_from_different_queries(tmp_path):
    baseline = _saved(tmp_path, [_result("bm25", [1.0] * 10)], fp="old")
    with pytest.raises(ValueError, match="can't be paired"):
        check_against(baseline, [_result("bm25", [1.0] * 10)], "new")


def test_bad_arguments_and_files(tmp_path):
    baseline = _saved(tmp_path, [_result("bm25", [1.0] * 10)])
    with pytest.raises(ValueError, match="unknown metric"):
        check_against(baseline, [_result("bm25", [1.0] * 10)], "abc", metrics=("recall@3",))
    with pytest.raises(ValueError, match="config 'a' appears twice"):
        save_run(tmp_path / "x.json", [_result("a", [1.0]), _result("a", [0.0])], "f", {})
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_run(bad)
    bad.write_text(json.dumps({"format": 99}))
    with pytest.raises(ValueError, match="not a rageval run"):
        load_run(bad)


def test_cli_save_then_gate_passes_on_the_same_code(tmp_path, capsys):
    run = tmp_path / "run.json"
    main([*ARGS, "--retrievers", "bm25", "hashing-512", "--save", str(run)])
    saved = json.loads(run.read_text())
    assert set(saved["configs"]) == {"bm25 + none", "hashing-512 + none"}
    assert len(saved["configs"]["bm25 + none"]["per_query"]["recall@10"]) == 200
    capsys.readouterr()
    main([*ARGS, "--retrievers", "bm25", "hashing-512", "--baseline", str(run)])
    out = capsys.readouterr()
    assert "| bm25 + none | recall@10 |" in out.out and "regressed" not in out.out.lower()
    assert "regression gate passed: 4 checks" in out.err


def test_cli_gate_exits_1_when_a_config_gets_worse(tmp_path, capsys):
    run = tmp_path / "run.json"
    main([*ARGS, "--retrievers", "bm25", "--save", str(run)])
    # pretend the saved BM25 was much better than it is: the rerun must now fail the gate
    doc = json.loads(run.read_text())
    for m, scores in doc["configs"]["bm25 + none"]["per_query"].items():
        doc["configs"]["bm25 + none"]["per_query"][m] = [1.0] * len(scores)
    run.write_text(json.dumps(doc))
    with pytest.raises(SystemExit) as e:
        main([*ARGS, "--retrievers", "bm25", "--baseline", str(run)])
    assert e.value.code == 1
    out = capsys.readouterr()
    assert "REGRESSED" in out.out and "regression gate FAILED" in out.err


def test_cli_gate_refuses_changed_chunking(tmp_path):
    run = tmp_path / "run.json"
    main([*ARGS, "--retrievers", "bm25", "--save", str(run)])
    with pytest.raises(SystemExit, match="can't be paired"):
        main([*ARGS, "--retrievers", "bm25", "--chunk-size", "200", "--baseline", str(run)])


def test_cli_rejects_a_missing_baseline_file(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main([*ARGS, "--baseline", str(tmp_path / "nope.json")])
    assert e.value.code == 2 and "--baseline" in capsys.readouterr().err


def test_committed_baseline_still_passes(capsys):
    """The baseline CI gates on must match today's data and code (regenerate it with --save)."""
    root = Path(__file__).parent.parent
    saved = load_run(root / "benchmarks" / "poker-heuristics.json")
    retrievers = [c.removesuffix(" + none") for c in saved["configs"]]
    retrievers = ["hybrid:bm25+hashing-512" if r.startswith("hybrid(") else r for r in retrievers]
    main([*ARGS, "--retrievers", *retrievers, "--baseline",
          str(root / "benchmarks" / "poker-heuristics.json")])
    assert "regression gate passed: 8 checks" in capsys.readouterr().err
