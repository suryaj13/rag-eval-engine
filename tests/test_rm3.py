import pytest

from rageval.bm25 import BM25Index, HybridIndex, RM3Index
from rageval.chunking import Chunk
from rageval.evaluate import build_index, evaluate, load_jsonl, make_index


def _index(texts: dict[str, str], **kw) -> tuple[BM25Index, RM3Index]:
    chunks = [Chunk(id=f"{k}#0", doc_id=k, text=v) for k, v in texts.items()]
    bm25, rm3 = BM25Index(), RM3Index(**kw)
    bm25.add(chunks)
    rm3.add(chunks)
    return bm25, rm3


def test_expansion_matches_the_formula_by_hand():
    # one feedback doc: P(d|q) = 1, P(w|d) = tf / |d| -> cats 2/3, sun 1/3
    _, rm3 = _index({"a": "cats cats sun", "b": "gpu kernels"}, fb_docs=1)
    w = rm3.expand("sun")
    assert w == pytest.approx({"sun": 0.5 * 1 + 0.5 * (1 / 3), "cats": 0.5 * (2 / 3)})


def test_feedback_docs_weighted_by_first_pass_score():
    # two feedback docs; their weights are their BM25 scores, normalised
    bm25, rm3 = _index({"a": "sun sun moon", "b": "sun star", "c": "gpu"}, fb_docs=2,
                       orig_weight=0.0)
    hits = {h.chunk.doc_id: h.score for h in bm25.search("sun", k=2)}
    pa, pb = hits["a"] / sum(hits.values()), hits["b"] / sum(hits.values())
    expected = {"sun": pa * 2 / 3 + pb / 2, "moon": pa / 3, "star": pb / 2}
    assert rm3.expand("sun") == pytest.approx(expected)


def test_weights_sum_to_one_and_keep_the_query():
    _, rm3 = _index({"a": "cats purr and sleep in the sun", "b": "dogs bark at the mail",
                     "c": "cats chase mice at night"}, fb_terms=3)
    w = rm3.expand("cats sleep")
    assert sum(w.values()) == pytest.approx(1.0)
    assert {"cats", "sleep"} <= set(w)
    assert len(set(w) - {"cats", "sleep"}) <= 3


def test_expansion_finds_a_passage_with_none_of_the_query_words():
    texts = {
        "seed": "feline cats nap in the warm sun",
        "target": "cats sleep in the warm sun all afternoon",
        "other": "the gpu kernel fuses attention",
    }
    bm25, rm3 = _index(texts, fb_docs=1)
    assert [h.chunk.doc_id for h in bm25.search("feline", k=3)] == ["seed"]
    assert [h.chunk.doc_id for h in rm3.search("feline", k=3)] == ["seed", "target"]


def test_orig_weight_one_ranks_like_bm25():
    corpus = load_jsonl("data/sample/corpus.jsonl")
    queries = load_jsonl("data/sample/queries.jsonl")
    plain = build_index(corpus, "bm25", 50, 10)
    only_q = build_index(corpus, "bm25-rm3@orig=1", 50, 10)
    for q in queries:
        a = [h.chunk.id for h in plain.search(q["query"], k=10)]
        b = [h.chunk.id for h in only_q.search(q["query"], k=10)]
        assert a == b, q["query"]


def test_no_match_returns_nothing():
    _, rm3 = _index({"a": "cats purr"})
    assert rm3.expand("zebra") == {} and rm3.search("zebra") == []
    assert RM3Index().search("anything") == []


@pytest.mark.parametrize(("spec", "name"), [
    ("bm25-rm3", "bm25-rm3"),
    ("bm25-rm3@fb=5", "bm25-rm3(fb=5, terms=10, orig=0.5)"),
    ("bm25-rm3@fb=3,terms=20,orig=0.7", "bm25-rm3(fb=3, terms=20, orig=0.7)"),
])
def test_spec_parsing(spec, name):
    assert make_index(spec).name == name


@pytest.mark.parametrize("spec", ["bm25-rm3@", "bm25-rm3@fb", "bm25-rm3@fb=x", "bm25-rm3@k=3",
                                  "bm25-rm3@orig=2", "bm25-rm3@fb=0", "bm25-rm3x"])
def test_bad_specs_are_refused(spec):
    with pytest.raises(ValueError):
        make_index(spec)


def test_rm3_inside_a_hybrid():
    hy = make_index("hybrid:bm25-rm3+hashing-256")
    assert isinstance(hy, HybridIndex) and isinstance(hy.a, RM3Index)
    assert hy.name == "hybrid(bm25-rm3 + hashing-256)"


def test_end_to_end_on_sample_set():
    corpus = load_jsonl("data/sample/corpus.jsonl")
    queries = load_jsonl("data/sample/queries.jsonl")
    res = evaluate(build_index(corpus, "bm25-rm3", 50, 10), queries)
    assert res.config == "bm25-rm3 + none"
    assert res.recall_at_10 >= 0.75
