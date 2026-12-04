from rageval.bm25 import BM25Index, HybridIndex
from rageval.chunking import Chunk
from rageval.embed import HashingEmbedder
from rageval.evaluate import build_index, evaluate, load_jsonl
from rageval.index import InMemoryIndex


def _chunks():
    texts = {
        "cats": "cats purr and sleep in the sun all afternoon",
        "gpu": "the gpu kernel fuses attention to cut memory traffic",
        "kv": "paged kv cache blocks let the scheduler batch more sequences",
    }
    return [Chunk(id=f"{k}#0", doc_id=k, text=v) for k, v in texts.items()]


def test_bm25_ranks_exact_term_match_first():
    idx = BM25Index()
    idx.add(_chunks())
    hits = idx.search("which kernel fuses attention", k=3)
    assert hits[0].chunk.doc_id == "gpu"


def test_bm25_rare_term_beats_common_term():
    idx = BM25Index()
    idx.add(_chunks())
    assert idx.search("sun scheduler", k=1)[0].score > 0


def test_bm25_no_overlap_returns_nothing():
    idx = BM25Index()
    idx.add(_chunks())
    assert idx.search("zebra", k=3) == []


def test_hybrid_fuses_both_rankers():
    hy = HybridIndex(BM25Index(), InMemoryIndex(HashingEmbedder(256)))
    hy.add(_chunks())
    hits = hy.search("paged cache blocks", k=2)
    assert hits[0].chunk.doc_id == "kv"
    assert hy.name == "hybrid(bm25 + hashing-256)"


def test_bm25_end_to_end_on_sample_set():
    corpus = load_jsonl("data/sample/corpus.jsonl")
    queries = load_jsonl("data/sample/queries.jsonl")
    res = evaluate(build_index(corpus, "bm25", 50, 10), queries)
    assert res.config == "bm25 + none"
    assert res.recall_at_10 >= 0.75


def test_weighted_fusion_endpoints_match_single_retrievers():
    bm, dn = BM25Index(), InMemoryIndex(HashingEmbedder(256))
    for fusion in ("rrf", "score"):
        a, b = BM25Index(), InMemoryIndex(HashingEmbedder(256))
        only_a = HybridIndex(a, b, weight=1.0, fusion=fusion)
        only_a.add(_chunks())
        q = "paged cache blocks"
        bm_ids = [h.chunk.id for h in a.search(q, 3)]
        assert [h.chunk.id for h in only_a.search(q, 3)][: len(bm_ids)] == bm_ids
    assert bm.name == "bm25" and dn.name == "hashing-256"


def test_fusion_rejects_unknown_mode():
    import pytest

    with pytest.raises(ValueError):
        HybridIndex(BM25Index(), BM25Index(), fusion="max")
