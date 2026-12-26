"""Cross-encoder reranking: depth, tie order, cost counting, and the real sentence-transformers
path on a tiny randomly initialised model built here, so no Hugging Face download is needed."""

from pathlib import Path

import numpy as np
import pytest

from rageval.chunking import Chunk
from rageval.cli import main
from rageval.evaluate import build_index, evaluate, load_jsonl
from rageval.index import Hit
from rageval.rerank import CrossEncoderReranker, NoopReranker, get_reranker

DATA = Path(__file__).parent.parent / "data" / "sample"


def hits(*doc_ids):
    return [Hit(Chunk(f"{d}#0", d, f"passage about {d}"), 1.0 - i / 10)
            for i, d in enumerate(doc_ids)]


class ScriptedScorer:
    """Scores a passage by a lookup on its doc id; records every predict() call."""

    def __init__(self, scores, default=0.0):
        self.scores, self.default, self.calls = scores, default, []

    def predict(self, pairs, batch_size=32):
        self.calls.append((list(pairs), batch_size))
        return np.array([self.scores.get(text.split()[-1], self.default) for _, text in pairs])


def order(ranked):
    return [h.chunk.doc_id for h in ranked]


def test_reranks_every_hit_by_score():
    rr = CrossEncoderReranker(ScriptedScorer({"c": 3.0, "a": 2.0, "b": 1.0}))
    out = rr.rerank("q", hits("a", "b", "c"))
    assert order(out) == ["c", "a", "b"]
    assert [h.score for h in out] == [3.0, 2.0, 1.0]
    assert rr.pairs_scored == 3 and rr.name == "ScriptedScorer"


def test_depth_rescores_only_the_head_and_keeps_the_tail_in_place():
    scorer = ScriptedScorer({"b": 5.0, "d": 9.0})
    rr = CrossEncoderReranker(scorer, depth=2)
    out = rr.rerank("q", hits("a", "b", "c", "d"))
    # "d" would win but sits below the depth, so the reranker never sees it
    assert order(out) == ["b", "a", "c", "d"]
    assert [text for _, text in scorer.calls[0][0]] == ["passage about a", "passage about b"]
    assert rr.pairs_scored == 2 and rr.name == "ScriptedScorer@2"


def test_depth_beyond_the_hit_list_scores_what_is_there():
    rr = CrossEncoderReranker(ScriptedScorer({"b": 1.0}), depth=10)
    assert order(rr.rerank("q", hits("a", "b"))) == ["b", "a"]
    assert rr.pairs_scored == 2


def test_ties_keep_the_retriever_order():
    rr = CrossEncoderReranker(ScriptedScorer({}, default=0.5))
    assert order(rr.rerank("q", hits("a", "b", "c"))) == ["a", "b", "c"]


def test_empty_hits_make_no_model_call():
    scorer = ScriptedScorer({})
    rr = CrossEncoderReranker(scorer, depth=3)
    assert rr.rerank("q", []) == []
    assert scorer.calls == [] and rr.pairs_scored == 0


def test_batch_size_is_passed_through():
    scorer = ScriptedScorer({})
    CrossEncoderReranker(scorer, batch_size=7).rerank("q", hits("a"))
    assert scorer.calls[0][1] == 7


@pytest.mark.parametrize("kw", [{"depth": 0}, {"depth": -1}, {"batch_size": 0}])
def test_rejects_bad_settings(kw):
    with pytest.raises(ValueError):
        CrossEncoderReranker(ScriptedScorer({}), **kw)


def test_wrong_number_of_scores_is_an_error():
    class Short:
        def predict(self, pairs, batch_size=32):
            return [1.0]

    with pytest.raises(ValueError, match="1 scores for 2 passages"):
        CrossEncoderReranker(Short()).rerank("q", hits("a", "b"))


def test_get_reranker_none_is_free():
    rr = get_reranker("none", depth=5)
    assert isinstance(rr, NoopReranker) and rr.pairs_scored == 0


def test_depth_decides_whether_a_buried_answer_is_rescued():
    """End to end on the sample set: an oracle reranker can only fix what it is shown."""
    corpus, queries = load_jsonl(DATA / "corpus.jsonl"), load_jsonl(DATA / "queries.jsonl")
    index = build_index(corpus, "hashing-64", size=50, overlap=10)

    class Oracle:
        gold = ""

        def predict(self, pairs, batch_size=32):
            return [1.0 if self.gold in text else 0.0 for _, text in pairs]

    oracle = Oracle()
    gold_text = {d["id"]: d["text"][:40] for d in corpus}

    class PerQuery(CrossEncoderReranker):
        def rerank(self, query, hs):
            q = next(q for q in queries if q["query"] == query)
            oracle.gold = gold_text[q["relevant"][0]]
            return super().rerank(query, hs)

    base = evaluate(index, queries)
    shallow = evaluate(index, queries, PerQuery(oracle, depth=1), candidates=50)
    deep = evaluate(index, queries, PerQuery(oracle, depth=50), candidates=50)
    assert shallow.mrr == pytest.approx(base.mrr)  # reordering one hit changes nothing
    assert deep.mrr == 1.0 and deep.recall_at_5 == 1.0
    assert shallow.rerank_pairs == 1.0
    assert 1.0 < deep.rerank_pairs <= 50
    assert base.rerank_pairs == 0.0


def test_cli_sweeps_depth_and_reports_cost(monkeypatch, capsys):
    made = []

    def fake_get(name, depth=None):
        if name == "none":
            return NoopReranker()
        made.append(depth)
        return CrossEncoderReranker(ScriptedScorer({}), depth=depth, name=name)

    monkeypatch.setattr("rageval.cli.get_reranker", fake_get)
    main(["eval", "--corpus", str(DATA / "corpus.jsonl"), "--queries", str(DATA / "queries.jsonl"),
          "--chunk-size", "50", "--overlap", "10", "--rerankers", "none", "ce",
          "--candidates", "20", "--rerank-depth", "1", "5"])
    out, err = capsys.readouterr()
    assert made == [1, 5]
    assert "+ none |" in out and "+ ce@1 |" in out and "+ ce@5 |" in out
    assert "ce@1: 1.0 reranker pairs per query" in err
    assert "ce@5: 5.0 reranker pairs per query" in err


@pytest.mark.parametrize("flags", [["--rerank-depth", "0"], ["--candidates", "0"],
                                   ["--candidates", "10", "--rerank-depth", "11"]])
def test_cli_rejects_bad_depth(flags):
    with pytest.raises(SystemExit):
        main(["eval", "--corpus", str(DATA / "corpus.jsonl"),
              "--queries", str(DATA / "queries.jsonl"), *flags])


# The real sentence-transformers path, on a tiny random BERT written to disk. The weights are
# random, so this checks plumbing (loading from a directory, scoring, normalising), not quality.

def _tiny_bert(path: Path, cross_encoder: bool) -> str:
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    torch.manual_seed(0)
    words = sorted({w for d in load_jsonl(DATA / "corpus.jsonl") for w in d["text"].lower().split()})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    path.mkdir()
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    transformers.BertTokenizerFast(str(path / "vocab.txt")).save_pretrained(path)
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                                     num_attention_heads=2, intermediate_size=64,
                                     max_position_embeddings=128, num_labels=1)
    cls = (transformers.BertForSequenceClassification if cross_encoder
           else transformers.BertModel)
    cls(config).eval().save_pretrained(path)
    return str(path)


def test_sentence_transformers_cross_encoder_from_a_local_dir(tmp_path):
    model_dir = _tiny_bert(tmp_path / "tiny-ce", cross_encoder=True)
    rr = CrossEncoderReranker(model_dir, depth=3, batch_size=2)
    assert rr.name == "tiny-ce@3"
    hs = hits("a", "b", "c", "d")
    out = rr.rerank("what is bm25", hs)
    assert sorted(order(out[:3])) == ["a", "b", "c"] and out[3] is hs[3]
    assert out[0].score >= out[1].score >= out[2].score
    assert rr.pairs_scored == 3


def test_sentence_transformer_embedder_from_a_local_dir(tmp_path):
    from rageval.embed import SentenceTransformerEmbedder

    model_dir = _tiny_bert(tmp_path / "tiny-bi", cross_encoder=False)
    emb = SentenceTransformerEmbedder(model_dir)
    vecs = emb.embed(["bm25 ranks passages", "poker regret", ""])
    assert emb.name == "tiny-bi" and vecs.shape == (3, 32) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_evaluate_accepts_a_reranker_that_does_not_count_pairs():
    class Reverse:
        name = "reverse"

        def rerank(self, query, hs):
            return hs[::-1]

    corpus, queries = load_jsonl(DATA / "corpus.jsonl"), load_jsonl(DATA / "queries.jsonl")
    index = build_index(corpus, "hashing-512", size=50, overlap=10)
    result = evaluate(index, queries, Reverse(), candidates=5)
    assert result.config.endswith("+ reverse") and result.rerank_pairs == 0.0
