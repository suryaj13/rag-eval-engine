import numpy as np
import pytest

from rageval.embed import HashingEmbedder
from rageval.evaluate import build_index, evaluate, load_jsonl, make_index
from rageval.hnsw import HNSW, HNSWIndex


def _unit(n: int, dim: int, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _exact(data: np.ndarray, q: np.ndarray, k: int) -> list[int]:
    return list(np.argsort(-(data @ q), kind="stable")[:k])


def test_recall_against_brute_force():
    data, queries = _unit(1500, 32, seed=1), _unit(50, 32, seed=2)
    g = HNSW(32, m=12, ef_construction=100, seed=0)
    g.add(data)
    hit = 0
    for q in queries:
        got = {i for i, _ in g.search(q, k=10, ef=100)}
        hit += len(got & set(_exact(data, q, 10)))
    assert hit / (10 * len(queries)) >= 0.95


def test_wider_beam_never_hurts_much_and_costs_more():
    data, queries = _unit(1500, 32, seed=3), _unit(40, 32, seed=4)
    g = HNSW(32, m=8, ef_construction=64, seed=0)
    g.add(data)

    def run(ef):
        before, hit = g.n_distance, 0
        for q in queries:
            hit += len({i for i, _ in g.search(q, k=10, ef=ef)} & set(_exact(data, q, 10)))
        return hit / (10 * len(queries)), (g.n_distance - before) / len(queries)

    (r_narrow, cost_narrow), (r_wide, cost_wide) = run(10), run(200)
    assert r_wide >= r_narrow
    assert cost_wide > cost_narrow
    assert cost_narrow < len(data)  # the whole point: a narrow beam scores a fraction of the corpus


def test_results_sorted_and_scores_are_cosine():
    data = _unit(300, 16, seed=5)
    g = HNSW(16, seed=0)
    g.add(data * 7.0)  # unnormalised input gets normalised
    q = data[42]
    res = g.search(q, k=5, ef=50)
    assert res[0][0] == 42 and res[0][1] == pytest.approx(1.0, abs=1e-5)
    scores = [s for _, s in res]
    assert scores == sorted(scores, reverse=True)
    for i, s in res:
        assert s == pytest.approx(float(data[i] @ q), abs=1e-5)


def test_degree_caps_respected():
    g = HNSW(16, m=4, ef_construction=32, seed=0)
    g.add(_unit(500, 16, seed=6))
    for layer, links in enumerate(g._links):
        cap = g.m0 if layer == 0 else g.m
        assert all(len(v) <= cap for v in links.values())
    stats = g.degree_stats()
    assert stats["nodes"] == 500 and stats["levels"] >= 2 and stats["max_degree_l0"] <= 8


def test_same_seed_same_graph_and_incremental_add():
    data = _unit(400, 8, seed=7)
    a, b = HNSW(8, seed=3), HNSW(8, seed=3)
    a.add(data)
    b.add(data[:150])
    b.add(data[150:])  # adding in batches builds the same graph as one batch
    assert a._links == b._links and a._entry == b._entry


def test_k_larger_than_index_and_empty_index():
    g = HNSW(4)
    assert g.search(np.ones(4), k=3) == []
    g.add(_unit(3, 4))
    assert len(g.search(np.ones(4), k=10)) == 3


def test_duplicate_and_zero_vectors_do_not_break_search():
    data = np.vstack([np.tile(_unit(1, 8), (50, 1)), np.zeros((5, 8)), _unit(100, 8, seed=9)])
    g = HNSW(8, m=4, seed=0)
    g.add(data)
    res = g.search(data[0], k=5, ef=50)
    assert len(res) == 5 and res[0][1] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(
    "kwargs",
    [{"dim": 0}, {"dim": 4, "m": 1}, {"dim": 4, "ef_search": 0}, {"dim": 4, "ef_construction": 0}],
)
def test_bad_params_rejected(kwargs):
    with pytest.raises(ValueError):
        HNSW(**kwargs)


def test_bad_shapes_rejected():
    g = HNSW(4)
    with pytest.raises(ValueError):
        g.add(np.ones((3, 5)))
    with pytest.raises(ValueError):
        g.add(np.ones(4))
    g.add(np.eye(4))
    with pytest.raises(ValueError):
        g.search(np.ones(5))
    with pytest.raises(ValueError):
        g.search(np.ones(4), k=0)


def test_make_index_spec():
    idx = make_index("hnsw:hashing-64")
    assert isinstance(idx, HNSWIndex) and idx.name.startswith("hashing-64 hnsw")
    for bad in ("hnsw:", "hnsw:bm25", "hnsw:hnsw:hashing-64"):
        with pytest.raises(ValueError):
            make_index(bad)


def test_hnsw_matches_exact_on_sample_eval():
    corpus = load_jsonl("data/sample/corpus.jsonl")
    queries = load_jsonl("data/sample/queries.jsonl")
    exact = evaluate(build_index(corpus, "hashing-512", 50, 10), queries)
    approx = evaluate(build_index(corpus, "hnsw:hashing-512", 50, 10), queries)
    # tiny corpus + ef >= candidates: the beam covers the graph, so results should match exactly
    assert approx.recall_at_5 == pytest.approx(exact.recall_at_5)
    assert approx.mrr == pytest.approx(exact.mrr)


def test_index_search_text():
    idx = HNSWIndex(HashingEmbedder(64))
    assert idx.search("anything") == []
    from rageval.chunking import chunk_text

    idx.add(chunk_text("d", "the quick brown fox jumps over the lazy dog " * 5, size=5, overlap=0))
    hits = idx.search("lazy dog", k=3)
    assert len(hits) == 3 and all(h.chunk.doc_id == "d" for h in hits)
