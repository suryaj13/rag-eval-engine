from pathlib import Path

from rageval.cli import main
from rageval.embed import HashingEmbedder
from rageval.evaluate import build_index, evaluate, load_jsonl

DATA = Path(__file__).parent.parent / "data" / "sample"


def test_hashing_baseline_beats_chance():
    corpus = load_jsonl(DATA / "corpus.jsonl")
    queries = load_jsonl(DATA / "queries.jsonl")
    index = build_index(corpus, HashingEmbedder(512), size=50, overlap=10)
    result = evaluate(index, queries)
    assert result.n_queries == len(queries)
    # 8 docs -> random MRR is ~0.34; a lexical baseline should clear it easily
    assert result.mrr > 0.6
    assert result.recall_at_5 >= result.mrr * 0.9


def test_cli_prints_table(capsys):
    main(["eval", "--corpus", str(DATA / "corpus.jsonl"), "--queries", str(DATA / "queries.jsonl")])
    out = capsys.readouterr().out
    assert "recall@5" in out and "hashing-512 + none" in out
